#!/usr/bin/env python
"""smol — local CLI for SmolLM3-3B on Apple Silicon (MLX, 8-bit weights).

Two models:
  base   HuggingFaceTB/SmolLM3-3B-Base  pretrained only; continues raw text
  chat   HuggingFaceTB/SmolLM3-3B       post-trained (mid-train, SFT, APO, merge)

  smol "Once upon a time"          base model, one-shot completion
  smol --chat "Explain entropy"    post-trained model, one-shot answer
  smol --compare "Explain entropy" same prompt to both, one after the other
  smol / smol --chat / smol --compare   (no prompt) interactive versions
"""
import argparse
import os
import shutil
import sys
import textwrap

# Silence Hugging Face progress bars / warnings before anything imports them.
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

BASE_MODEL = "mlx-community/SmolLM3-3B-Base-8bit"
CHAT_MODEL = "mlx-community/SmolLM3-3B-8bit"

TTY = sys.stdout.isatty()
DIM = "\033[2m" if TTY else ""
BOLD = "\033[1m" if TTY else ""
CYAN = "\033[36m" if TTY else ""
GREEN = "\033[32m" if TTY else ""
RST = "\033[0m" if TTY else ""


# --------------------------------------------------------------------------- engine

def resolve_model(repo):
    """Use the local HF cache when possible (no network, no progress output)."""
    if os.path.isdir(repo):
        return repo
    from huggingface_hub import snapshot_download
    try:
        return snapshot_download(repo, local_files_only=True)
    except Exception:
        print(f"{DIM}Downloading {repo} (first run only)...{RST}", file=sys.stderr)
        return snapshot_download(repo)


class Engine:
    """A loaded model plus a KV cache. Each call reuses the longest token
    prefix shared with the previous call, so continuing a document or a
    conversation only processes the new tokens."""

    def __init__(self, model_id, temp, top_p, max_tokens, stops=()):
        from mlx_lm import load
        from mlx_lm.models.cache import make_prompt_cache
        self.model_id = model_id
        self.model, self.tok = load(resolve_model(model_id))
        self.cache = make_prompt_cache(self.model)
        self.cached = []          # token ids currently held in self.cache
        self.temp, self.top_p = temp, top_p
        self.max_tokens, self.stops = max_tokens, list(stops)
        self.last = None

    def _sync_cache(self, tokens):
        from mlx_lm.models.cache import trim_prompt_cache
        n = 0
        for a, b in zip(self.cached, tokens):
            if a != b:
                break
            n += 1
        n = min(n, len(tokens) - 1)  # always feed at least one token
        if len(self.cached) > n:
            trim_prompt_cache(self.cache, len(self.cached) - n)
        self.cached = list(tokens[:n])
        return tokens[n:]

    def _record_cache(self, ids, interrupted):
        """Generation is pipelined, so the cache may be one token ahead of
        what was yielded; trim it. After Ctrl+C, start the cache fresh."""
        from mlx_lm.models.cache import make_prompt_cache, trim_prompt_cache
        off = getattr(self.cache[0], "offset", None)
        if interrupted or off is None:
            self.cache, self.cached = make_prompt_cache(self.model), []
            return
        if off > len(ids):
            trim_prompt_cache(self.cache, off - len(ids))
            off = len(ids)
        self.cached = list(ids[:off])

    def run(self, tokens, out=sys.stdout, color="", fix_first_space=True):
        """Stream a continuation of `tokens`.
        Returns (text, generated_ids, cut_by_stop_or_ctrl_c)."""
        from mlx_lm import stream_generate
        from mlx_lm.sample_utils import make_sampler
        feed = self._sync_cache(tokens)
        sampler = make_sampler(temp=self.temp, top_p=self.top_p if self.temp > 0 else 0.0)

        gen, ids, printed, cut, interrupted, last = "", [], 0, False, False, None
        out.write(color)
        try:
            for resp in stream_generate(self.model, self.tok, feed, max_tokens=self.max_tokens,
                                        sampler=sampler, prompt_cache=self.cache):
                chunk = resp.text
                if last is None and fix_first_space:
                    # mlx-lm's BPE streaming detokenizer strips the first token's
                    # leading space (fine for chat, wrong for raw completion).
                    first = self.tok.decode([resp.token])
                    lead = first[: len(first) - len(first.lstrip())]
                    if lead and not chunk.startswith(lead):
                        chunk = lead + chunk
                last = resp
                ids.append(resp.token)
                gen += chunk
                hits = [gen.index(s) for s in self.stops if s in gen]
                if hits:
                    gen, cut = gen[:min(hits)], True
                    break
                # Hold back a tail that might be the start of a stop string.
                hold = max((k for s in self.stops for k in range(1, len(s))
                            if gen.endswith(s[:k])), default=0)
                if len(gen) - hold > printed:
                    out.write(gen[printed:len(gen) - hold])
                    out.flush()
                    printed = len(gen) - hold
        except KeyboardInterrupt:
            cut = interrupted = True  # keep whatever was generated so far
        out.write(gen[printed:] + (RST if color else ""))
        out.flush()
        self._record_cache(tokens + ids, interrupted)
        self.last = last
        return gen, ids, cut

    def stats(self):
        r = self.last
        if r is None:
            return ""
        return (f"[prompt {r.prompt_tps:.0f} tok/s | gen {r.generation_tps:.0f} tok/s | "
                f"{r.generation_tokens} tokens | peak mem {r.peak_memory:.2f} GB]")


class BaseDoc:
    """Raw-text completion with the pretrained model: a growing document."""

    def __init__(self, engine):
        self.e = engine
        self.text, self.tokens = "", []

    def reset(self):
        self.text, self.tokens = "", []

    def generate(self, text, out=sys.stdout, color=""):
        tokens = self.tokens if (text == self.text and self.tokens) else self.e.tok.encode(text)
        if not tokens:
            return ""
        gen, ids, cut = self.e.run(tokens, out, color)
        self.text = text + gen
        # Exact token ids when untouched; re-tokenize if we cut the text.
        self.tokens = tokens + ids if not cut else self.e.tok.encode(self.text)
        return gen


# --------------------------------------------------------------------------- search tool

SEARCH_TOOL = {"type": "function", "function": {
    "name": "wikipedia_search",
    "description": "Search Wikipedia and return the introductions of the top matching articles.",
    "parameters": {"type": "object", "properties": {
        "query": {"type": "string", "description": "Search query"}}, "required": ["query"]}}}

# Wording chosen by testing variants (see evals/): longer bullet-list prompts made this
# 3B model hallucinate again, and asking it to "search again" just repeated bad queries.
SYSTEM_STRICT = (
    "You are a helpful assistant with a wikipedia_search tool. For any factual question, "
    "search first. Answer ONLY using information found in the search results. If the results "
    "do not contain the answer, say that you could not find it. Do not guess. "
    "Creative requests like poems or stories do not need a search: write them yourself. "
    "Answer concisely.")
SYSTEM_LOOSE = ("You are a helpful assistant. Use the wikipedia_search tool to look up facts "
                "before answering factual questions. Answer concisely.")

_UA = {"User-Agent": "smol-cli/0.1 (local research tool)"}
_WIKI_CACHE = {}


def _wiki_get(params):
    import json, time, urllib.error, urllib.parse, urllib.request
    url = "https://en.wikipedia.org/w/api.php?" + urllib.parse.urlencode({**params, "format": "json"})
    if url not in _WIKI_CACHE:
        for attempt in range(5):
            try:
                req = urllib.request.Request(url, headers=_UA)
                with urllib.request.urlopen(req, timeout=20) as r:
                    _WIKI_CACHE[url] = json.load(r)
                break
            except urllib.error.HTTPError as e:
                if e.code != 429 or attempt == 4:
                    raise
                # Rate limited: honor Retry-After if given, else back off.
                try:
                    wait = float(e.headers.get("Retry-After", ""))
                except ValueError:
                    wait = 5 * (attempt + 1)
                print(f"{DIM}   (Wikipedia rate limit, waiting {wait:.0f}s){RST}", file=sys.stderr)
                time.sleep(min(wait, 60))
    return _WIKI_CACHE[url]


def wiki_search(query, k=3):
    """Return (titles, text) for the top-k Wikipedia articles' introductions."""
    hits = _wiki_get({"action": "query", "list": "search", "srsearch": query,
                      "srlimit": k})["query"]["search"]
    titles = [h["title"] for h in hits]
    if not titles:
        return [], "No results."
    pages = _wiki_get({"action": "query", "prop": "extracts", "exintro": 1, "explaintext": 1,
                       "titles": "|".join(titles)})["query"]["pages"].values()
    rank = {t: i for i, t in enumerate(titles)}
    pages = sorted(pages, key=lambda p: rank.get(p["title"], 99))
    return ([p["title"] for p in pages],
            "\n\n".join(f"## {p['title']}\n{p.get('extract', '')[:1500]}" for p in pages))


TOOL_CALL_RE = None


def parse_tool_calls(text):
    """Extract tool calls. Accepts strict JSON and the Python-dict style
    quoting that appears in SmolLM3's training data."""
    import ast, json, re
    global TOOL_CALL_RE
    TOOL_CALL_RE = TOOL_CALL_RE or re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)
    calls = []
    for blob in TOOL_CALL_RE.findall(text):
        obj = None
        for loader in (json.loads, ast.literal_eval):
            try:
                obj = loader(blob)
                break
            except Exception:
                pass
        calls.append(obj if isinstance(obj, dict) else {"_raw": blob})
    return calls


class HideToolCalls:
    """Output wrapper: streams text normally but hides everything from
    '<tool_call>' onward (we show a friendly search line instead)."""
    TAG = "<tool_call>"

    def __init__(self, out):
        self.out, self.buf, self.hidden = out, "", False

    def write(self, s):
        if self.hidden:
            return
        self.buf += s
        i = self.buf.find(self.TAG)
        if i >= 0:
            self.out.write(self.buf[:i])
            self.hidden, self.buf = True, ""
            return
        hold = max((k for k in range(1, len(self.TAG)) if self.buf.endswith(self.TAG[:k])),
                   default=0)
        self.out.write(self.buf[:len(self.buf) - hold])
        self.buf = self.buf[len(self.buf) - hold:]

    def flush(self):
        self.out.flush()

    def finish(self):
        if not self.hidden:
            self.out.write(self.buf)
        self.buf = ""


class Chat:
    """Multi-turn chat with the post-trained model via its chat template.
    With search=True the model can call a live Wikipedia search tool."""

    def __init__(self, engine, think=False, system=None, search=False, strict=True,
                 max_steps=4):
        self.e, self.think, self.system = engine, think, system
        self.search, self.strict, self.max_steps = search, strict, max_steps
        self.messages = []
        self.sources = []        # (query, result text) from the last turn

    def reset(self):
        self.messages = []

    def _system(self):
        if self.system:
            return self.system
        if self.search:
            return SYSTEM_STRICT if self.strict else SYSTEM_LOOSE
        return None

    def ask(self, user_text, out=sys.stdout, color="", keep_history=True):
        import json
        history = self.messages + [{"role": "user", "content": user_text}]
        sysmsg = self._system()
        kw = {"xml_tools": [json.dumps(SEARCH_TOOL)]} if self.search else {}
        self.sources = []
        gen = ""
        for step in range(self.max_steps + 1):
            msgs = ([{"role": "system", "content": sysmsg}] if sysmsg else []) + history
            tokens = self.e.tok.apply_chat_template(
                msgs, add_generation_prompt=True, enable_thinking=self.think, tokenize=True, **kw)
            if isinstance(tokens, dict):  # some tokenizer versions return a BatchEncoding
                tokens = tokens["input_ids"]
            sink = HideToolCalls(out) if self.search else out
            gen, _, _ = self.e.run(list(tokens), sink, color, fix_first_space=False)
            if self.search:
                sink.finish()
                out.write(RST)
                out.flush()
            history.append({"role": "assistant", "content": gen})
            calls = parse_tool_calls(gen) if self.search else []
            if not calls:
                break
            if step == self.max_steps:
                out.write(f"\n{DIM}(stopped after {self.max_steps} searches){RST}")
                break
            results = []
            for call in calls[:3]:
                name = call.get("name")
                query = (call.get("arguments") or {}).get("query") if name == "wikipedia_search" else None
                if not query:
                    out.write(f"{DIM}⚠ model made an invalid tool call: "
                              f"{json.dumps(call)[:120]}{RST}\n")
                    results.append(json.dumps({"name": name, "content":
                                               "Error: unknown tool or missing 'query'."}))
                    continue
                out.write(f"{DIM}🔎 searching Wikipedia: {query}{RST}\n")
                out.flush()
                try:
                    titles, text = wiki_search(query)
                except Exception as e:
                    titles, text = [], f"Search failed: {e}"
                out.write(f"{DIM}   found: {', '.join(titles) or 'nothing'}{RST}\n")
                self.sources.append((query, text))
                results.append(json.dumps({"name": "wikipedia_search", "content": text}))
            history.append({"role": "tool", "content":
                            "<tool_response>\n" + "\n".join(results) + "\n</tool_response>\n"})
        if keep_history:
            self.messages = history
        return gen


# --------------------------------------------------------------------------- display

def header(label, color, model_id):
    print(f"{color}{BOLD}── {label} {RST}{DIM}{model_id}{RST}")


def columns(left_title, left, right_title, right):
    width = shutil.get_terminal_size((120, 40)).columns
    col = max(30, (width - 3) // 2)

    def wrap(t):
        lines = []
        for para in t.split("\n"):
            lines += textwrap.wrap(para, col) or [""]
        return lines
    L, R = wrap(left), wrap(right)
    print(f"{CYAN}{BOLD}{left_title:<{col}}{RST} │ {GREEN}{BOLD}{right_title}{RST}")
    print("─" * col + "─┼─" + "─" * col)
    for i in range(max(len(L), len(R))):
        a = L[i] if i < len(L) else ""
        b = R[i] if i < len(R) else ""
        print(f"{a:<{col}} │ {b}")


class _Null:
    def write(self, _): pass
    def flush(self): pass


def compare(doc, chat, prompt, side_by_side, verbose):
    """Same prompt to both models. Base continues it as raw text; the
    post-trained model receives it as a user message (single turn)."""
    doc.reset()
    if side_by_side:
        print(f"{DIM}(generating both...){RST}", file=sys.stderr)
        a = doc.generate(prompt, out=_Null())
        b = chat.ask(prompt, out=_Null(), keep_history=False)
        columns("BASE (pretrained)", prompt + a, "POST-TRAINED (chat)", b.strip())
        return
    header("BASE · pretrained, continues your text", CYAN, doc.e.model_id)
    print(prompt, end="")
    doc.generate(prompt, color=CYAN)
    print()
    if verbose:
        print(f"{DIM}{doc.e.stats()}{RST}")
    print()
    header("POST-TRAINED · answers you as a chat assistant", GREEN, chat.e.model_id)
    chat.ask(prompt, color=GREEN, keep_history=False)
    print()
    if verbose:
        print(f"{DIM}{chat.e.stats()}{RST}")


# --------------------------------------------------------------------------- interactive

HELP = f"""{DIM}Commands (all modes):
  line ending in \\  continue input on the next line
  /reset        clear the document / conversation
  /temp 0.8     temperature (0 = greedy)     /tokens 300   max new tokens per turn
  /settings     show settings                /help  /quit   (Ctrl+C stops generation)
Base mode:     <Enter> keep going · +<text> append then continue · /show · /stop <str>
Chat mode:     /think on|off  toggle step-by-step reasoning
               /search on|off give it a live Wikipedia search tool
               /strict on|off with search: answer only from results, else say "not found"
               /sources       show the raw search results from the last answer
Compare mode:  /cols on|off   side-by-side columns (waits for both) · /think on|off{RST}"""


def read_input(prompt=">>> "):
    lines = []
    while True:
        line = input("... " if lines else prompt)
        if line.endswith("\\"):
            lines.append(line[:-1])
            continue
        lines.append(line)
        return "\n".join(lines)


def interactive(mode, doc, chat, opts):
    try:
        import readline  # noqa: F401  (arrow keys + history)
    except ImportError:
        pass
    intro = {"base": "base model: it continues your text",
             "chat": "post-trained model: ask it anything",
             "compare": "every prompt goes to BOTH models"}[mode]
    print(f"{DIM}smol · {mode} mode · {intro} · /help for commands{RST}")
    engines = [x.e for x in (doc, chat) if x is not None]

    while True:
        try:
            line = read_input({"base": ">>> ", "chat": "you> ", "compare": "both> "}[mode])
        except EOFError:
            print()
            return
        except KeyboardInterrupt:
            print()
            continue

        cmd, _, arg = line.strip().partition(" ")
        if line.startswith("/"):
            if cmd in ("/quit", "/exit", "/q"):
                return
            elif cmd == "/help":
                print(HELP)
            elif cmd == "/reset":
                for x in (doc, chat):
                    if x is not None:
                        x.reset()
                print(f"{DIM}(cleared){RST}")
            elif cmd == "/show" and doc is not None:
                print(doc.text or f"{DIM}(empty){RST}")
            elif cmd == "/temp":
                try:
                    for e in engines:
                        e.temp = float(arg)
                except ValueError:
                    print(f"{DIM}usage: /temp 0.7{RST}")
            elif cmd == "/tokens":
                try:
                    for e in engines:
                        e.max_tokens = int(arg)
                except ValueError:
                    print(f"{DIM}usage: /tokens 300{RST}")
            elif cmd == "/stop" and doc is not None:
                doc.e.stops = [arg.encode().decode("unicode_escape")] + doc.e.stops if arg else []
                print(f"{DIM}stops: {doc.e.stops!r}{RST}")
            elif cmd == "/think" and chat is not None:
                chat.think = arg.lower() not in ("off", "0", "false", "no")
                print(f"{DIM}thinking {'on' if chat.think else 'off'}{RST}")
            elif cmd == "/search" and chat is not None:
                chat.search = arg.lower() not in ("off", "0", "false", "no")
                print(f"{DIM}search {'on' if chat.search else 'off'}{RST}")
            elif cmd == "/strict" and chat is not None:
                chat.strict = arg.lower() not in ("off", "0", "false", "no")
                print(f"{DIM}strict {'on: answers only from search results' if chat.strict else 'off'}{RST}")
            elif cmd == "/sources" and chat is not None:
                if not chat.sources:
                    print(f"{DIM}(no searches in the last answer){RST}")
                for q, text in chat.sources:
                    print(f"{DIM}── query: {q}{RST}\n{text}\n")
            elif cmd == "/cols":
                opts.columns = arg.lower() not in ("off", "0", "false", "no")
                print(f"{DIM}columns {'on' if opts.columns else 'off'}{RST}")
            elif cmd == "/settings":
                e = engines[0]
                extra = f" think={chat.think} search={chat.search} strict={chat.strict}" if chat else ""
                extra += f" stops={doc.e.stops!r}" if doc else ""
                print(f"{DIM}temp={e.temp} top_p={e.top_p} tokens={e.max_tokens}{extra}{RST}")
            else:
                print(f"{DIM}unknown command, try /help{RST}")
            continue

        try:
            if mode == "compare":
                if line.strip():
                    print()
                    compare(doc, chat, line, opts.columns, opts.verbose)
                    print()
                continue
            if mode == "chat":
                if line.strip():
                    chat.ask(line, color=GREEN)
                    print("\n")
                continue
        except KeyboardInterrupt:  # e.g. Ctrl+C during a web search
            print(f"{RST}\n{DIM}(interrupted){RST}")
            continue
        # base mode
        if line == "":
            if not doc.text:
                continue
            text = doc.text
            print(f"{DIM}(continuing){RST}")
        elif line.startswith("+"):
            text = doc.text + line[1:]
        else:
            text = line
        doc.generate(text, color=CYAN)
        print()


# --------------------------------------------------------------------------- main

def main():
    p = argparse.ArgumentParser(
        description="SmolLM3-3B locally: base (pretrained) and post-trained chat models",
        epilog="Run with no prompt in a terminal for interactive mode.")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--chat", action="store_true", help="Use the post-trained chat model")
    mode.add_argument("--compare", action="store_true", help="Send the prompt to both models")
    p.add_argument("prompt", nargs="?", help="Prompt text (or pipe via stdin)")
    p.add_argument("-i", "--interactive", action="store_true", help="Force interactive mode")
    p.add_argument("-n", "--max-new-tokens", type=int, default=None,
                   help="Max new tokens (default 200; 512 for chat/compare, 2048 with --think)")
    p.add_argument("-t", "--temperature", type=float, default=None,
                   help="Default 0.7 for base, 0.6 for chat (SmolLM3's recommendation)")
    p.add_argument("--top-p", type=float, default=0.9)
    p.add_argument("--greedy", action="store_true", help="Deterministic decoding (temp 0)")
    p.add_argument("--think", action="store_true", help="Chat model reasons step by step first")
    p.add_argument("--system", help="System prompt for the chat model")
    p.add_argument("--search", action="store_true",
                   help="Give the chat model a live Wikipedia search tool (implies --chat)")
    p.add_argument("--loose", action="store_true",
                   help="With --search: don't force answers to come only from search results")
    p.add_argument("--columns", action="store_true",
                   help="With --compare: print results side by side (waits for both)")
    p.add_argument("--stop", action="append", default=[], help="Stop string for base (repeatable)")
    p.add_argument("--base-model", default=BASE_MODEL, help="HF repo or local path")
    p.add_argument("--chat-model", default=CHAT_MODEL, help="HF repo or local path")
    p.add_argument("--no-echo", action="store_true", help="Base: don't print the prompt")
    p.add_argument("-v", "--verbose", action="store_true", help="Print speed stats")
    args = p.parse_args()

    m = "compare" if args.compare else "chat" if (args.chat or args.search) else "base"
    go_interactive = args.interactive or (args.prompt is None and sys.stdin.isatty())
    prompt = args.prompt
    if not go_interactive and prompt is None:
        prompt = sys.stdin.read()
        if not prompt.strip():
            p.error("no prompt given")

    n = args.max_new_tokens or (2048 if args.think else 200 if m == "base" else 512)
    def temp(default):
        return 0.0 if args.greedy else (args.temperature if args.temperature is not None
                                        else default)

    doc = chat = None
    if m in ("base", "compare"):
        doc = BaseDoc(Engine(args.base_model, temp(0.7), args.top_p, n, args.stop))
    if m in ("chat", "compare"):
        chat = Chat(Engine(args.chat_model, temp(0.6), 0.95, n), args.think, args.system,
                    search=args.search, strict=not args.loose)

    if go_interactive:
        interactive(m, doc, chat, args)
    elif m == "compare":
        compare(doc, chat, prompt, args.columns, args.verbose)
    elif m == "chat":
        chat.ask(prompt, color=GREEN)
        print()
        if args.verbose:
            print(f"{DIM}{chat.e.stats()}{RST}", file=sys.stderr)
    else:
        if not args.no_echo:
            print(prompt, end="", flush=True)
        doc.generate(prompt)
        print()
        if args.verbose:
            print(f"{DIM}{doc.e.stats()}{RST}", file=sys.stderr)


if __name__ == "__main__":
    main()

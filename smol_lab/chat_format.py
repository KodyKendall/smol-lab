"""From OpenAI-style messages to the exact text the model sees, and back.

This is the heart of "how chat works": a chat model only ever sees one long string.
The chat template wraps each message in special tokens, tools are described in plain
text inside the system message, and tool calls are just text the model writes between
tags, which we parse into JSON. Each model family has its own "dialect":

  SmolLM3   <|im_start|>role ... <|im_end|>   <tool_call>{...}</tool_call>   tool results
            go back as <tool_response> text in a user turn
  Nemotron  <SPECIAL_10>System / <SPECIAL_11>User / <SPECIAL_11>Assistant ... <SPECIAL_12>
            <TOOLCALL>[{...}, ...]</TOOLCALL>   tool results as <TOOL_RESPONSE>[...] in a
            user turn; reasoning is switched with "/think" or "/no_think" in the system prompt
"""
from __future__ import annotations

import ast
import json
import re
import uuid
from dataclasses import dataclass

IM_START = "<|im_start|>"


@dataclass(frozen=True)
class Dialect:
    name: str
    turn_re: str                 # regex that matches the start of each rendered block
    tool_open: str
    tool_close: str
    tools_header: str            # where tool definitions start inside the system block
    tool_list: bool              # one tag holds a JSON list of calls (Nemotron)


SMOL = Dialect("smollm3", re.escape(IM_START), "<tool_call>", "</tool_call>", "### Tools", False)
NEMOTRON = Dialect("nemotron", r"<SPECIAL_1[01]>", "<TOOLCALL>", "</TOOLCALL>",
                   "You can use the following tools", True)
# Your own nanochat runs: <|bos|><|user_start|>…<|user_end|><|assistant_start|>…<|assistant_end|>.
# No system turn (a system prompt is glued onto the first user message) and no JSON tool calls.
NANOCHAT = Dialect("nanochat", r"<\|(?:user|assistant)_start\|>", "<tool_call>", "</tool_call>", "\x00", False)
DIALECTS = {"smollm3": SMOL, "nemotron": NEMOTRON, "nanochat": NANOCHAT}


def dialect_of(spec) -> Dialect:
    family = getattr(spec, "family", "smollm3")
    if family.startswith("nanochat"):
        return NANOCHAT
    return DIALECTS.get(family, SMOL)


# --------------------------------------------------------------------------- input side

def content_text(content) -> str:
    """OpenAI content can be a string or a list of parts; we keep the text parts."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(p.get("text", "") for p in content
                       if isinstance(p, dict) and p.get("type") in ("text", "input_text"))
    return str(content)


def _maybe_json(s):
    if isinstance(s, (dict, list)):
        return s
    try:
        return json.loads(s)
    except Exception:
        return s


def to_template_messages(messages: list[dict], dialect: Dialect = SMOL) -> list[dict]:
    """Convert OpenAI chat messages to the messages the chat template expects.
    (SmolLM3 rules below; Nemotron's template takes OpenAI-style tool_calls and
    role "tool" messages directly, see _nemotron_messages.)

    * all system/developer messages are merged into one leading system message
      (the template only reads messages[0] as the system prompt)
    * assistant tool_calls become <tool_call>{json}</tool_call> text
    * tool results become <tool_response>{json}</tool_response> text, which the
      template renders as a *user* turn (that is how SmolLM3 was trained)
    """
    if dialect is NEMOTRON:
        return _nemotron_messages(messages)
    if dialect is NANOCHAT:
        return _nanochat_messages(messages)
    systems, out, names = [], [], {}
    for m in messages:
        role = m.get("role")
        text = content_text(m.get("content"))
        if role in ("system", "developer"):
            systems.append(text)
        elif role == "user":
            out.append({"role": "user", "content": text})
        elif role == "assistant":
            parts = [text] if text else []
            for tc in m.get("tool_calls") or []:
                fn = tc.get("function", {})
                names[tc.get("id")] = fn.get("name")
                parts.append("<tool_call>\n" + json.dumps(
                    {"name": fn.get("name"), "arguments": _maybe_json(fn.get("arguments") or {})})
                    + "\n</tool_call>")
            out.append({"role": "assistant", "content": "\n".join(parts)})
        elif role == "tool":
            name = m.get("name") or names.get(m.get("tool_call_id")) or "tool"
            block = ("<tool_response>\n" + json.dumps({"name": name, "content": _maybe_json(text)})
                     + "\n</tool_response>")
            if out and out[-1]["role"] == "tool":          # several results -> one turn
                out[-1]["content"] += "\n" + block
            else:
                out.append({"role": "tool", "content": block})
    if systems:
        out.insert(0, {"role": "system", "content": "\n\n".join(systems)})
    return out


def _nanochat_messages(messages: list[dict]) -> list[dict]:
    """nanochat's format needs strictly alternating user/assistant turns: system
    messages go first (the template glues them onto the first user turn) and
    consecutive same-role messages are merged."""
    systems, out = [], []
    for m in messages:
        role = m.get("role")
        text = content_text(m.get("content"))
        if role in ("system", "developer"):
            systems.append(text)
            continue
        role = "assistant" if role == "assistant" else "user"
        if out and out[-1]["role"] == role:
            out[-1]["content"] += "\n\n" + text
        else:
            out.append({"role": role, "content": text})
    if systems:
        out.insert(0, {"role": "system", "content": "\n\n".join(systems)})
    return out


def _nanochat_segments(engine, tmsgs, text) -> list[dict]:
    bos = "<|bos|>" if text.startswith("<|bos|>") else ""
    blocks = _blocks(text[len(bos):], NANOCHAT)
    has_sys = bool(tmsgs) and tmsgs[0]["role"] == "system"
    body = tmsgs[1:] if has_sys else tmsgs
    if len(blocks) != len(body) + 1:
        return [{"kind": "other", "text": b, "label": "block"} for b in [bos] + blocks if b]
    segs = [{"kind": "bos", "text": bos, "label": "Beginning-of-sequence token (every training document started with it)"}] if bos else []
    for i, (m, b) in enumerate(zip(body, blocks[:-1])):
        label = m["role"].capitalize()
        if i == 0 and has_sys:
            label += " (with the system prompt glued on: nanochat has no system turn)"
        segs.append({"kind": m["role"], "text": b, "message_index": i + (1 if has_sys else 0), "label": label})
    segs.append({"kind": "generation_prompt", "text": blocks[-1],
                 "label": "Generation prompt: tells the model it's the assistant's turn"})
    return segs


def _nemotron_messages(messages: list[dict]) -> list[dict]:
    systems, out = [], []
    for m in messages:
        role = m.get("role")
        text = content_text(m.get("content"))
        if role in ("system", "developer"):
            systems.append(text)
        elif role == "assistant":
            a = {"role": "assistant", "content": text}
            calls = [{"function": {"name": (tc.get("function") or {}).get("name"),
                                   "arguments": _maybe_json((tc.get("function") or {}).get("arguments") or {})}}
                     for tc in m.get("tool_calls") or []]
            if calls:
                a["tool_calls"] = calls
            out.append(a)
        elif role == "tool":
            out.append({"role": "tool", "content": text})
        else:
            out.append({"role": "user", "content": text})
    if systems:
        out.insert(0, {"role": "system", "content": "\n\n".join(systems)})
    return out


def base_transcript(messages: list[dict]) -> tuple[str, list[dict]]:
    """The base model has no chat template, so we write a plain transcript.
    Returns (text, segments). It will usually keep writing new 'User:' turns,
    so callers add '\\nUser:' as a stop string."""
    segs, parts = [], []
    for i, m in enumerate(messages):
        role = m["role"]
        if role == "system":
            t = m["content"] + "\n\n"
        elif role in ("user", "tool"):
            t = f"User: {m['content']}\n\n"
        else:
            t = f"Assistant: {m['content']}\n\n"
        parts.append(t)
        segs.append({"kind": role, "message_index": i, "text": t})
    cue = "Assistant:"
    parts.append(cue)
    segs.append({"kind": "generation_prompt", "text": cue,
                 "label": "Cue for the model to continue as the assistant"})
    return "".join(parts), segs


def _blocks(text: str, dialect: Dialect) -> list[str]:
    """Split rendered text at each turn marker (text before the first marker is
    kept with the first block, e.g. Nemotron's leading <SPECIAL_10>System)."""
    starts = [m.start() for m in re.finditer(dialect.turn_re, text)]
    if dialect is NEMOTRON:
        starts = [0] + [i for i in starts if i > 0 and text.startswith("<SPECIAL_11>", i)]
    if not starts:
        return [text]
    return [text[a:b] for a, b in zip(starts, starts[1:] + [len(text)])]


def template_segments(engine, tmsgs, text, tools, enable_thinking) -> list[dict]:
    """Split the rendered prompt into labelled blocks for the context-window view."""
    dialect = getattr(engine, "dialect", SMOL)
    if dialect is NANOCHAT:
        return _nanochat_segments(engine, tmsgs, text)
    blocks = _blocks(text, dialect)
    has_sys = bool(tmsgs) and tmsgs[0]["role"] == "system"
    body = tmsgs[1:] if has_sys else tmsgs
    continuing = False
    if dialect is NEMOTRON:        # consecutive tool results share one rendered user turn
        body = [m for i, m in enumerate(body) if not (m["role"] == "tool" and i and body[i - 1]["role"] == "tool")]
        # A trailing assistant message is rendered *inside* the generation prompt
        # (the model is asked to continue it), not as its own turn.
        if body and body[-1]["role"] == "assistant":
            body, continuing = body[:-1], True
    segs = []
    if len(blocks) != len(body) + 2:               # unexpected shape: one block per chunk
        return [{"kind": "other", "text": b, "label": "block"} for b in blocks]
    sys_block = blocks[0]
    if tools:
        no_tools = engine.apply_chat_template(tmsgs, tools=None, enable_thinking=enable_thinking)
        plain = _blocks(no_tools, dialect)[0]
        n_sys, n_plain = len(engine.encode(sys_block)), len(engine.encode(plain))
        tools_start = sys_block.find(dialect.tools_header)
        segs.append({"kind": "system", "text": sys_block[:tools_start] if tools_start > 0 else plain,
                     "tokens": n_plain, "auto": not has_sys,
                     "label": "System prompt" + ("" if has_sys else " (default, added by the chat template)")})
        segs.append({"kind": "tools", "text": sys_block[tools_start:] if tools_start > 0 else "",
                     "tokens": n_sys - n_plain, "label": "Tool definitions (rendered into the system prompt)"})
    else:
        segs.append({"kind": "system", "text": sys_block, "auto": not has_sys,
                     "label": "System prompt" + ("" if has_sys else " (default, added by the chat template)")})
    offset = 1 if has_sys else 0
    for i, (m, b) in enumerate(zip(body, blocks[1:-1])):
        segs.append({"kind": m["role"], "text": b, "message_index": i + offset,
                     "label": {"tool": "Tool result (sent as a user turn)"}.get(m["role"], m["role"].capitalize())})
    if continuing:
        segs.append({"kind": "generation_prompt", "text": blocks[-1],
                     "label": "Generation prompt + the last assistant message (the model continues it)"})
        return segs
    segs.append({"kind": "generation_prompt", "text": blocks[-1],
                 "label": "Generation prompt: tells the model it's the assistant's turn"
                          + (" (open <think> = it starts by reasoning)" if enable_thinking and dialect is NEMOTRON
                             else "" if enable_thinking else " (empty <think> block = reasoning off)")})
    return segs


# --------------------------------------------------------------------------- output side

def parse_tool_call(blob: str):
    """SmolLM3 usually emits strict JSON, but its training data also used Python-dict
    quoting ({'name': ...}), so we accept both. Returns (name, arguments_dict) or None."""
    calls = parse_tool_calls(blob)
    return calls[0] if len(calls) == 1 else None


def parse_tool_calls(blob: str) -> list:
    """All calls in one tag body: a single object (SmolLM3) or a JSON list of them
    (Nemotron). Returns [(name, arguments_dict), ...]; [] if unparseable."""
    for loader in (json.loads, ast.literal_eval):
        try:
            obj = loader(blob.strip())
        except Exception:
            continue
        objs = obj if isinstance(obj, list) else [obj]
        out = []
        for o in objs:
            if not (isinstance(o, dict) and o.get("name")):
                return []
            args = o.get("arguments", o.get("parameters", {}))
            out.append((o["name"], _maybe_json(args) if isinstance(args, str) else args))
        return out
    return []


class TagSplitter:
    """Streaming parser that routes model output into channels:
         content    normal text
         reasoning  inside <think>...</think>
         tool       inside <tool_call>...</tool_call> (collected, never streamed as text)
    Partial tags at the end of a chunk are held back until we know what they are."""

    OPEN = {"<think>": "reasoning", "<tool_call>": "tool"}
    CLOSE = {"reasoning": "</think>", "tool": "</tool_call>"}

    def __init__(self, dialect: Dialect = SMOL, mode: str = "content"):
        # mode="reasoning" when the prompt already opened <think> (Nemotron, reasoning on)
        self.OPEN = {"<think>": "reasoning", dialect.tool_open: "tool"}
        self.CLOSE = {"reasoning": "</think>", "tool": dialect.tool_close}
        self.mode, self.buf = mode, ""
        self.tool_blobs: list[str] = []
        self._tool = ""

    def _candidates(self):
        return list(self.OPEN) if self.mode == "content" else [self.CLOSE[self.mode]]

    def _out(self, out, text):
        if not text:
            return
        if self.mode == "tool":
            self._tool += text
        else:
            out.append((self.mode, text))

    def feed(self, text: str) -> list[tuple[str, str]]:
        out = []
        self.buf += text
        while True:
            found = [(self.buf.find(t), t) for t in self._candidates() if t in self.buf]
            if found:
                i, tag = min(found)
                self._out(out, self.buf[:i])
                self.buf = self.buf[i + len(tag):]
                if self.mode == "content":
                    self.mode = self.OPEN[tag]
                else:
                    if self.mode == "tool":
                        self.tool_blobs.append(self._tool)
                        self._tool = ""
                    self.mode = "content"
                continue
            hold = max((k for t in self._candidates() for k in range(1, len(t))
                        if self.buf.endswith(t[:k])), default=0)
            self._out(out, self.buf[:len(self.buf) - hold])
            self.buf = self.buf[len(self.buf) - hold:]
            return out

    def flush(self) -> list[tuple[str, str]]:
        out = []
        self._out(out, self.buf)
        self.buf = ""
        if self.mode == "tool" and self._tool.strip():   # unterminated call: try it anyway
            self.tool_blobs.append(self._tool)
            self._tool = ""
        return out


def split_output(text: str) -> dict:
    """Non-streaming version: content, reasoning and parsed tool calls."""
    sp = TagSplitter()
    chunks = sp.feed(text) + sp.flush()
    return finish_parse(sp, chunks)


def finish_parse(sp: TagSplitter, chunks) -> dict:
    content = "".join(t for ch, t in chunks if ch == "content")
    reasoning = "".join(t for ch, t in chunks if ch == "reasoning")
    calls, bad = [], []
    for blob in sp.tool_blobs:
        parsed = parse_tool_calls(blob)
        for name, args in parsed:
            calls.append({"id": "call_" + uuid.uuid4().hex[:12], "type": "function",
                          "function": {"name": name, "arguments": json.dumps(args)}})
        if not parsed:
            bad.append(blob)
    return {"content": content.strip(), "reasoning": reasoning.strip() or None,
            "tool_calls": calls, "unparsed_tool_calls": bad}


def forced_prefill(tool_choice, tools, dialect: Dialect = SMOL) -> str:
    """tool_choice='required' or a named function is enforced by *prefilling* the start
    of the assistant's reply, so the model can only continue a tool call."""
    if not tools or tool_choice in (None, "auto", "none"):
        return ""
    start = '<TOOLCALL>[{"name": "' if dialect is NEMOTRON else '<tool_call>\n{"name": "'
    if tool_choice == "required":
        return start
    if isinstance(tool_choice, dict):
        name = (tool_choice.get("function") or {}).get("name")
        if name:
            return start + name + '", "arguments": '
    return ""


SPECIAL_RE = re.compile(r"<\|[a-z_]+\|>|<SPECIAL_\d+>")

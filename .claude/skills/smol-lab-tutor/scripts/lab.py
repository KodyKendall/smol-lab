#!/usr/bin/env python3
"""Run smol-lab experiments from the terminal and print compact, teachable results.

Usage (run ensure_server.sh first):
  lab.py status
  lab.py tokenize "text"
  lab.py next "text so far" [--model smollm3-base] [--temp 1.0] [--k 10] [--sample]
  lab.py score "exact text" [--model smollm3-base] [--show 40]
  lab.py complete "raw prompt" [--max 80] [--temp 0.7] [--seed 1]
  lab.py chat "message" [--model smollm3|smollm3-think|smollm3-base] [--system S]
              [--tools calculator,wikipedia_search,get_weather] [--choice auto|required|none]
              [--context N] [--max N] [--temp T] [--seed S] [--history file.json] [--run-tools]
  lab.py render "message" [--model smollm3] [--system S] [--tools ...] [--think] [--context N]
                 [--reply "assistant reply"] [--score smollm3-base,smollm3-sft,...]
  lab.py compare "prompt" [--max 80] [--temp 0.7]
  lab.py run <run_id> [--show 60]
  lab.py runs [--n 10]

Every generation prints a run id and an inspector URL; open it to see the same thing visually.
Only the Python standard library is used. Server URL: $SMOL_LAB_URL, else ~/.smol-lab/server.url.
"""
import argparse
import json
import math
import os
import sys
import urllib.error
import urllib.request


def base_url():
    url = os.environ.get("SMOL_LAB_URL")
    if not url:
        try:
            url = open(os.path.expanduser("~/.smol-lab/server.url")).read().strip()
        except OSError:
            sys.exit("No server URL. Run scripts/ensure_server.sh first (or set SMOL_LAB_URL).")
    return url.rstrip("/")


def call(path, body=None):
    req = urllib.request.Request(base_url() + path, method="POST" if body is not None else "GET",
                                 data=json.dumps(body).encode() if body is not None else None,
                                 headers={"content-type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        try:
            msg = json.load(e)["error"]["message"]
        except Exception:
            msg = str(e)
        sys.exit(f"API error {e.code}: {msg}")
    except urllib.error.URLError as e:
        sys.exit(f"Cannot reach smol-lab at {base_url()} ({e.reason}). Run scripts/ensure_server.sh.")


def vis(t):
    """Make whitespace visible: ' the' -> '␣the', '\\n' -> '\\n'."""
    return json.dumps(t, ensure_ascii=False)[1:-1].replace(" ", "␣") if t is not None else "∅"


def pct(p):
    return "   –  " if p is None else f"{100 * p:5.1f}%" if p >= 0.001 else f"{100 * p:.3f}%"


def bar(p, width=24):
    n = int(round((p or 0) * width))
    return "█" * n + "·" * (width - n)


def metrics_line(sm):
    m = sm.get("metrics", {})
    return (f"run {sm['run_id']} · TTFT {m.get('ttft_ms')} ms · {m.get('decode_tps')} tok/s · "
            f"prompt {m.get('prompt_tokens')} tok ({m.get('cached_tokens')} cached) · "
            f"completion {m.get('completion_tokens')} tok\ninspect: {sm['inspect_url']}")


# ---------------------------------------------------------------------------- commands

def status(a):
    h = call("/health")
    print(f"smol-lab {h['version']} at {base_url()} · loaded: {', '.join(h['loaded']) or 'none'}")
    for m in call("/api/models")["models"]:
        print(f"  {m['id']:17} {m['stage']:17} {'downloaded' if m['downloaded'] else 'NOT downloaded'}"
              f"{' · loaded' if m['loaded'] else ''}")


def tokenize(a):
    r = call("/api/tokenize", {"text": a.text, "model": a.model})
    print(f"{r['count']} tokens · {r['characters']} chars · {r['bytes']} UTF-8 bytes · "
          f"{r['characters'] / max(1, r['count']):.2f} chars/token")
    print(" | ".join(f"{vis(t['text'])}({t['id']})" for t in r["tokens"]))
    odd = [t for t in r["tokens"] if "�" in t["text"]]
    if odd:
        print(f"note: {len(odd)} token(s) are partial UTF-8 bytes (shown as �): "
              + ", ".join(t["bytes"] for t in odd[:6]))


def next_(a):
    r = call("/api/next_token", {"text": a.text, "model": a.model, "top_k": a.k,
                                 "temperature": a.temp, "sample": a.sample})
    print(f"model {r['model']} · {r['prompt_tokens']} prompt tokens · entropy {r['entropy_bits']:.2f} bits · "
          f"top {len(r['top'])} hold {pct(r['top_mass']).strip()} (raw) / {pct(r['top_mass_t']).strip()} at T={a.temp}")
    print(f"  {'token':<18} {'raw p':>7}  {'p at T':>7}")
    for t in r["top"]:
        print(f"  {vis(t['text'])[:18]:<18} {pct(t['prob'])}  {pct(t['prob_t'])}  {bar(t['prob_t'])}")
    if r.get("sampled"):
        s = r["sampled"]
        print(f"sampled at T={a.temp}: {vis(s['text'])} (raw p {pct(s['prob']).strip()}, p at T {pct(s['prob_t']).strip()})")


def score(a):
    r = call("/api/score", {"text": a.text, "model": a.model})
    print(f"model {r['model']} · {r['count']} tokens · loss {r['loss_nats']:.3f} nats/token "
          f"({r['bits_per_token']:.2f} bits) · perplexity {r['perplexity']:.2f} · "
          f"model's top guess was right {100 * r['top1_accuracy']:.0f}% of the time")
    print(f"  {'token':<16} {'p':>7} {'-log p':>7}  rank  model expected")
    toks = r["tokens"]
    shown = toks if len(toks) <= a.show else toks[: a.show]
    for t in shown:
        if t["logprob"] is None:
            print(f"  {vis(t['text'])[:16]:<16}    (first token: nothing to predict it from)")
            continue
        flag = "  ← surprising" if t["prob"] < 0.05 else ""
        exp = "" if t["rank"] == 0 else vis(t["best"])[:14]
        print(f"  {vis(t['text'])[:16]:<16} {pct(t['prob'])} {-t['logprob']:7.2f}  {t['rank']:>4}  {exp}{flag}")
    if len(toks) > a.show:
        print(f"  … {len(toks) - a.show} more tokens")


def complete(a):
    body = {"model": a.model, "prompt": a.text, "max_tokens": a.max, "temperature": a.temp}
    if a.seed is not None:
        body["seed"] = a.seed
    r = call("/v1/completions", body)
    c = r["choices"][0]
    print(f"[prompt] {a.text}\n[continuation] {c['text']}\n[finish] {c['finish_reason']}")
    print(metrics_line(r["smol_lab"]))


def _tools(names):
    if not names:
        return None
    defs = {t["function"]["name"]: t for t in call("/api/tools")["tools"]}
    unknown = [n for n in names.split(",") if n not in defs]
    if unknown:
        sys.exit(f"unknown tool(s) {unknown}; available: {list(defs)}")
    return [defs[n] for n in names.split(",")]


def chat(a):
    messages = json.load(open(a.history)) if a.history else []
    if a.system:
        messages = [{"role": "system", "content": a.system}] + [m for m in messages if m["role"] != "system"]
    messages.append({"role": "user", "content": a.text})
    tools = _tools(a.tools)
    for step in range(6):
        body = {"model": a.model, "messages": messages, "max_tokens": a.max, "logprobs": True, "top_logprobs": 3}
        for k, v in (("temperature", a.temp), ("seed", a.seed), ("context_limit", a.context)):
            if v is not None:
                body[k] = v
        if tools:
            body["tools"], body["tool_choice"] = tools, (a.choice if step == 0 else "auto")
        r = call("/v1/chat/completions", body)
        msg, fin = r["choices"][0]["message"], r["choices"][0]["finish_reason"]
        if msg.get("reasoning_content"):
            print(f"[reasoning, {len(msg['reasoning_content'])} chars] {msg['reasoning_content'][:600]}"
                  + ("…" if len(msg["reasoning_content"]) > 600 else ""))
        if msg.get("content"):
            print(f"[assistant] {msg['content']}")
        for tc in msg.get("tool_calls") or []:
            print(f"[tool call] {tc['function']['name']}({tc['function']['arguments']})")
        print(f"[finish] {fin}")
        for w in r["smol_lab"].get("warnings", []):
            print(f"[warning] {w}")
        print(metrics_line(r["smol_lab"]))
        messages.append({k: v for k, v in msg.items() if k != "reasoning_content"})
        if not (a.run_tools and msg.get("tool_calls")):
            break
        for tc in msg["tool_calls"]:
            res = call("/api/tools/call", {"name": tc["function"]["name"], "arguments": tc["function"]["arguments"]})
            out = json.dumps(res["result"])
            print(f"[tool result] {out[:400]}{'…' if len(out) > 400 else ''}")
            messages.append({"role": "tool", "tool_call_id": tc["id"], "name": tc["function"]["name"], "content": out})
    if a.history:
        json.dump(messages, open(a.history, "w"), indent=1)


def render(a):
    messages = ([{"role": "system", "content": a.system}] if a.system else []) + [{"role": "user", "content": a.text}]
    if a.reply:
        messages.append({"role": "assistant", "content": a.reply})
    body = {"model": a.model, "messages": messages, "enable_thinking": a.think}
    if a.context:
        body["context_limit"] = a.context
    if a.tools:
        body["tools"] = _tools(a.tools)
    r = call("/api/render", body)
    c = r["context"]
    print(f"{c['prompt_tokens']} prompt tokens + {c['max_new_tokens']} reserved for the reply / {c['context_limit']:,} limit · "
          f"KV cache {c['kv_bytes_per_token']:,} bytes/token → {c['kv_cache_mb_prompt']} MB now, {c['kv_cache_mb_at_limit']} MB if full")
    for s in r["segments"]:
        print(f"  {s['tokens']:6,}  {s.get('label') or s['kind']}")
    for w in r["warnings"]:
        print(f"[warning] {w}")
    print("----- exact text the model sees -----")
    print(r["text"])
    for m in [m.strip() for m in (a.score or "").split(",") if m.strip()]:
        sc = call("/api/score", {"text": r["text"], "model": m})
        print(f"score with {m:17} perplexity {sc['perplexity']:.2f} · loss {sc['loss_nats']:.3f} nats/token")


def compare(a):
    """Same prompt to several models. No chat template (random, base) -> raw text continuation;
    chat template -> the prompt as a user message."""
    info = {m["id"]: m for m in call("/api/models")["models"]}
    for mid in [m.strip() for m in a.models.split(",") if m.strip()]:
        m = info.get(mid)
        if m is None:
            print(f"=== {mid}: unknown model (choose from {', '.join(info)})\n"); continue
        head = f"=== {m['stage']} · {mid}"
        if not m["downloaded"]:
            print(f"{head}: not downloaded (uv run smol-lab-fetch {mid}, ~6 GB download, 3.3 GB kept)\n"); continue
        if m["chat_template"]:
            r = call("/v1/chat/completions", {"model": mid, "messages": [{"role": "user", "content": a.text}],
                                              "max_tokens": a.max, "temperature": a.temp, "seed": a.seed})
            msg = r["choices"][0]["message"]
            text = (f"<think>{msg['reasoning_content']}</think>\n" if msg.get("reasoning_content") else "") + (msg["content"] or "")
            print(f"{head} · answers it as a chat message · run {r['smol_lab']['run_id']}\n{text}\n")
        else:
            r = call("/v1/completions", {"model": mid, "prompt": a.text, "max_tokens": a.max,
                                         "temperature": a.temp, "seed": a.seed})
            print(f"{head} · continues the raw text · run {r['smol_lab']['run_id']}\n{a.text}{r['choices'][0]['text']}\n")


def run(a):
    r = call(f"/api/runs/{a.run_id}")
    print(f"run {r['id']} · {r['endpoint']} · {r['model']} · finish {r['finish_reason']} · "
          f"T={r['params']['temperature']} top_p={r['params']['top_p']}")
    c = r["context"]
    print(f"context: {c['prompt_tokens']} prompt + {c['max_new_tokens']} reserved / {c['context_limit']:,}")
    for s in r["prompt"]["segments"]:
        print(f"  {s['tokens']:6,}  {s.get('label') or s['kind']}")
    for d in r.get("dropped", []):
        print(f"  dropped: {d['role']} ({d['tokens']} tokens)")
    probs = [math.exp(t["logprob"]) for t in r["tokens"]]
    if probs:
        print(f"generated {len(probs)} tokens · mean p {sum(probs) / len(probs):.2f} · "
              f"{sum(p < 0.5 for p in probs)} below 50%")
    for t, p in list(zip(r["tokens"], probs))[: a.show]:
        alts = ", ".join(f"{vis(x[2])} {pct(math.exp(x[1])).strip()}" for x in t["top"][:3] if x[0] != t["id"])
        print(f"  {vis(t['text'])[:18]:<18} {pct(p)}  {('alts: ' + alts) if p < 0.9 else ''}")
    m = r["metrics"]
    print(f"metrics: TTFT {m.get('ttft_ms')} ms · prefill {m.get('prefill_tps')} tok/s · decode {m.get('decode_tps')} tok/s · "
          f"cached {m.get('cached_tokens')} · KV {m.get('kv_cache_mb')} MB · peak mem {m.get('peak_memory_gb')} GB")


def runs(a):
    for r in call(f"/api/runs?limit={a.n}")["runs"]:
        print(f"{r['id']}  {r['endpoint']:17} {r['model']:14} {r['prompt_tokens']:>6}→{r['completion_tokens']:<5} "
              f"{r['finish_reason'] or '':10} {r['preview'][:60]!r}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("status"); s.set_defaults(fn=status)
    s = sub.add_parser("tokenize"); s.add_argument("text"); s.add_argument("--model", default="smollm3"); s.set_defaults(fn=tokenize)
    s = sub.add_parser("next"); s.add_argument("text"); s.add_argument("--model", default="smollm3-base")
    s.add_argument("--temp", type=float, default=1.0); s.add_argument("--k", type=int, default=10)
    s.add_argument("--sample", action="store_true"); s.set_defaults(fn=next_)
    s = sub.add_parser("score"); s.add_argument("text"); s.add_argument("--model", default="smollm3-base")
    s.add_argument("--show", type=int, default=40); s.set_defaults(fn=score)
    s = sub.add_parser("complete"); s.add_argument("text"); s.add_argument("--model", default="smollm3-base")
    s.add_argument("--max", type=int, default=80); s.add_argument("--temp", type=float, default=0.7)
    s.add_argument("--seed", type=int); s.set_defaults(fn=complete)
    s = sub.add_parser("chat"); s.add_argument("text"); s.add_argument("--model", default="smollm3")
    s.add_argument("--system"); s.add_argument("--tools"); s.add_argument("--choice", default="auto")
    s.add_argument("--context", type=int); s.add_argument("--max", type=int, default=400)
    s.add_argument("--temp", type=float); s.add_argument("--seed", type=int)
    s.add_argument("--history", help="JSON file holding the conversation; read and updated")
    s.add_argument("--run-tools", action="store_true", help="execute tool calls and continue the loop")
    s.set_defaults(fn=chat)
    s = sub.add_parser("render"); s.add_argument("text"); s.add_argument("--model", default="smollm3")
    s.add_argument("--system"); s.add_argument("--tools"); s.add_argument("--think", action="store_true")
    s.add_argument("--context", type=int)
    s.add_argument("--reply", help="add this assistant reply after the message")
    s.add_argument("--score", help="comma-separated models: score the rendered text with each (how at home is each "
                                   "training stage in this exact format?)")
    s.set_defaults(fn=render)
    s = sub.add_parser("compare", help="same prompt to several training stages")
    s.add_argument("text"); s.add_argument("--max", type=int, default=80)
    s.add_argument("--models", default="smollm3-base,smollm3",
                   help="comma-separated, in training order: smollm3-random, smollm3-base, smollm3-midtrain, "
                        "smollm3-sft, smollm3-apo, smollm3")
    s.add_argument("--temp", type=float, default=0.7); s.add_argument("--seed", type=int, default=None)
    s.set_defaults(fn=compare)
    s = sub.add_parser("run"); s.add_argument("run_id"); s.add_argument("--show", type=int, default=60); s.set_defaults(fn=run)
    s = sub.add_parser("runs"); s.add_argument("--n", type=int, default=10); s.set_defaults(fn=runs)
    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()

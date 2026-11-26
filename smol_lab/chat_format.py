"""From OpenAI-style messages to the exact text SmolLM3 sees, and back.

This is the heart of "how chat works": a chat model only ever sees one long string.
The chat template wraps each message in special tokens (<|im_start|>role ... <|im_end|>),
tools are described in plain text inside the system message, and tool calls are just
text the model writes between <tool_call> tags, which we parse into JSON.
"""
from __future__ import annotations

import ast
import json
import re
import uuid

IM_START = "<|im_start|>"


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


def to_template_messages(messages: list[dict]) -> list[dict]:
    """Convert OpenAI chat messages to the messages SmolLM3's template expects.

    * all system/developer messages are merged into one leading system message
      (the template only reads messages[0] as the system prompt)
    * assistant tool_calls become <tool_call>{json}</tool_call> text
    * tool results become <tool_response>{json}</tool_response> text, which the
      template renders as a *user* turn (that is how SmolLM3 was trained)
    """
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


def template_segments(engine, tmsgs, text, tools, enable_thinking) -> list[dict]:
    """Split the rendered prompt into labelled blocks for the context-window view."""
    blocks = [IM_START + b for b in text.split(IM_START)[1:]]
    has_sys = bool(tmsgs) and tmsgs[0]["role"] == "system"
    body = tmsgs[1:] if has_sys else tmsgs
    segs = []
    if len(blocks) != len(body) + 2:               # unexpected shape: one block per chunk
        return [{"kind": "other", "text": b, "label": "block"} for b in blocks]
    sys_block = blocks[0]
    if tools:
        no_tools = engine.apply_chat_template(tmsgs, tools=None, enable_thinking=enable_thinking)
        plain = IM_START + no_tools.split(IM_START)[1]
        n_sys, n_plain = len(engine.encode(sys_block)), len(engine.encode(plain))
        tools_start = sys_block.find("### Tools")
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
    segs.append({"kind": "generation_prompt", "text": blocks[-1],
                 "label": "Generation prompt: tells the model it's the assistant's turn"
                          + ("" if enable_thinking else " (empty <think> block = reasoning off)")})
    return segs


# --------------------------------------------------------------------------- output side

def parse_tool_call(blob: str):
    """SmolLM3 usually emits strict JSON, but its training data also used Python-dict
    quoting ({'name': ...}), so we accept both. Returns (name, arguments_dict) or None."""
    for loader in (json.loads, ast.literal_eval):
        try:
            obj = loader(blob.strip())
        except Exception:
            continue
        if isinstance(obj, dict) and obj.get("name"):
            args = obj.get("arguments", obj.get("parameters", {}))
            return obj["name"], _maybe_json(args) if isinstance(args, str) else args
    return None


class TagSplitter:
    """Streaming parser that routes model output into channels:
         content    normal text
         reasoning  inside <think>...</think>
         tool       inside <tool_call>...</tool_call> (collected, never streamed as text)
    Partial tags at the end of a chunk are held back until we know what they are."""

    OPEN = {"<think>": "reasoning", "<tool_call>": "tool"}
    CLOSE = {"reasoning": "</think>", "tool": "</tool_call>"}

    def __init__(self):
        self.mode, self.buf = "content", ""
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
        parsed = parse_tool_call(blob)
        if parsed:
            name, args = parsed
            calls.append({"id": "call_" + uuid.uuid4().hex[:12], "type": "function",
                          "function": {"name": name, "arguments": json.dumps(args)}})
        else:
            bad.append(blob)
    return {"content": content.strip(), "reasoning": reasoning.strip() or None,
            "tool_calls": calls, "unparsed_tool_calls": bad}


def forced_prefill(tool_choice, tools) -> str:
    """tool_choice='required' or a named function is enforced by *prefilling* the start
    of the assistant's reply, so the model can only continue a tool call."""
    if not tools or tool_choice in (None, "auto", "none"):
        return ""
    if tool_choice == "required":
        return '<tool_call>\n{"name": "'
    if isinstance(tool_choice, dict):
        name = (tool_choice.get("function") or {}).get("name")
        if name:
            return '<tool_call>\n{"name": "' + name + '", "arguments": '
    return ""


SPECIAL_RE = re.compile(r"<\|[a-z_]+\|>")

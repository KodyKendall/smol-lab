"""Turn the engine's token stream into text: detokenization, stop strings, cancellation."""
from __future__ import annotations


class IncrementalDetokenizer:
    """Decode a growing list of token ids into text deltas.

    Decoding token-by-token is wrong for byte-level BPE: one character (an emoji, an
    accented letter) can span several tokens, and decoding them alone gives '�'.
    So we re-decode a small window and only release text once it is complete."""

    def __init__(self, decode):
        self.decode = decode
        self.ids: list[int] = []
        self.prefix = 0   # start of the window we re-decode
        self.read = 0     # tokens [prefix, read) are already released

    def push(self, token_id: int) -> str:
        self.ids.append(token_id)
        before = self.decode(self.ids[self.prefix:self.read])
        after = self.decode(self.ids[self.prefix:])
        if len(after) > len(before) and not after.endswith("�"):
            delta = after[len(before):]
            self.prefix, self.read = self.read, len(self.ids)
            return delta
        return ""


def _held_suffix(text: str, stops: list[str]) -> int:
    """Length of the longest suffix of `text` that could be the start of a stop string."""
    return max((k for s in stops for k in range(1, len(s)) if text.endswith(s[:k])), default=0)


def run_generation(engine, prompt_ids, *, max_tokens, temperature, top_p, top_logprobs=5,
                   stop=(), seed=None, emit, cancel, snapshot_at=None):
    """Run on the worker thread. Emits:
         {"type": "token", "token": {...}, "delta": str}   once per generated token
         {"type": "done", "finish_reason", "text", "tokens", "stats", "stop_hit"}
    `delta` is the text that became safe to show (stop strings are never leaked)."""
    stops = [s for s in (stop or []) if s]
    detok = IncrementalDetokenizer(engine.decode)
    text, released, tokens = "", 0, []
    finish, stop_hit = "length", None
    gen = engine.generate(prompt_ids, max_tokens=max_tokens, temperature=temperature,
                          top_p=top_p, top_logprobs=top_logprobs, seed=seed,
                          **({"snapshot_at": snapshot_at} if snapshot_at else {}))
    try:
        for tok in gen:
            tok["text"] = engine.decode([tok["id"]])
            tok["top"] = [[i, lp, engine.decode([i])] for i, lp in tok["top"]]
            tokens.append(tok)
            if cancel.is_set():
                finish = "cancelled"
                break
            if tok["eos"]:
                finish = "stop"
                emit({"type": "token", "token": tok, "delta": ""})
                break
            text += detok.push(tok["id"])
            hits = [(text.find(s), s) for s in stops if s in text]
            if hits:
                cut, stop_hit = min(hits)
                text = text[:cut]
                emit({"type": "token", "token": tok, "delta": text[released:]})
                released = len(text)
                finish = "stop"
                break
            safe = len(text) - _held_suffix(text, stops)
            delta = text[released:safe] if safe > released else ""
            released = max(released, safe)
            emit({"type": "token", "token": tok, "delta": delta})
    finally:
        gen.close()
    if released < len(text):
        emit({"type": "token", "token": None, "delta": text[released:]})
    emit({"type": "done", "finish_reason": finish, "text": text, "tokens": tokens,
          "stats": dict(engine.last_stats), "stop_hit": stop_hit})

"""Build the exact prompt for a request and fit it into the context window.

Shared by /v1/chat/completions, /v1/completions and the lab's /api/render
(which shows the prompt and context breakdown *without* generating)."""
from __future__ import annotations

from dataclasses import dataclass, field

from . import chat_format as cf

DEFAULT_CHAT_MAX_TOKENS = 1024
DEFAULT_THINK_MAX_TOKENS = 4096
DEFAULT_COMPLETION_MAX_TOKENS = 128


BOS_LABEL = "Beginning-of-sequence token (every training document started with it)"


def add_bos(spec, engine, ids: list[int]) -> list[int]:
    """Put the model's beginning-of-sequence token in front, if it uses one and it isn't there."""
    if not getattr(spec, "bos", ""):
        return ids
    bos = engine.encode(spec.bos)
    return ids if ids[:len(bos)] == bos else bos + ids


class RequestError(ValueError):
    def __init__(self, message, param=None, code=None, extra=None):
        super().__init__(message)
        self.param, self.code, self.extra = param, code, extra or {}


@dataclass
class Prepared:
    kind: str                      # "chat" | "completion"
    prompt_ids: list[int]
    prompt_text: str
    segments: list[dict]
    max_tokens: int
    context_limit: int
    temperature: float
    top_p: float
    stop: list[str]
    seed: int | None = None
    enable_thinking: bool = False
    tools: list | None = None
    prefill: str = ""
    dropped: list[dict] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    template_messages: list[dict] | None = None
    # Mamba (Nemotron) caches can't be rewound, so the engine saves a copy of the cache
    # after this many prompt tokens: where the next turn's prompt will start to differ
    # (just before the generation prompt). None = no snapshot needed.
    snapshot_at: int | None = None
    starts_in_reasoning: bool = False   # prompt ends inside an open <think> (Nemotron)

    def context_info(self, arch: dict) -> dict:
        n = len(self.prompt_ids)
        per_tok = arch.get("kv_bytes_per_token")
        return {
            "prompt_tokens": n,
            "max_new_tokens": self.max_tokens,
            "context_limit": self.context_limit,
            "model_max_context": arch.get("max_context"),
            "used_fraction": round((n + self.max_tokens) / self.context_limit, 4),
            "kv_bytes_per_token": per_tok,
            "kv_cache_mb_prompt": round(n * per_tok / 1e6, 1) if per_tok else None,
            "kv_cache_mb_at_limit": round(self.context_limit * per_tok / 1e6, 1) if per_tok else None,
        }


def _sampling(spec, body, kind):
    d = spec.defaults
    temp = body.get("temperature")
    top_p = body.get("top_p")
    temp = d.get("temperature", 0.7) if temp is None else float(temp)
    top_p = d.get("top_p", 1.0) if top_p is None else float(top_p)
    if not 0 <= temp <= 2:
        raise RequestError("temperature must be between 0 and 2", "temperature")
    stop = body.get("stop") or []
    if isinstance(stop, str):
        stop = [stop]
    return temp, top_p, list(stop)


def _limits(engine, body, default_max):
    model_max = engine.arch.get("max_context") or 65536
    limit = int(body.get("context_limit") or model_max)
    if limit < 16:
        raise RequestError("context_limit must be at least 16", "context_limit")
    if limit > model_max:
        raise RequestError(f"context_limit {limit} exceeds this model's maximum ({model_max})",
                           "context_limit")
    mt = body.get("max_completion_tokens") or body.get("max_tokens") or default_max
    return limit, int(mt)


def _count(segments, engine):
    for s in segments:
        if "tokens" not in s:
            s["tokens"] = len(engine.encode(s["text"]))
    return segments


def prepare_chat(engine, spec, body: dict) -> Prepared:
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        raise RequestError("'messages' must be a non-empty list", "messages")
    think = body.get("enable_thinking")
    if think is None:
        think = (body.get("chat_template_kwargs") or {}).get("enable_thinking", spec.think)
    think = bool(think)
    temp, top_p, stop = _sampling(spec, body, "chat")
    limit, max_tokens = _limits(engine, body, DEFAULT_THINK_MAX_TOKENS if think else DEFAULT_CHAT_MAX_TOKENS)
    strategy = body.get("truncation", "drop_oldest")
    if strategy not in ("drop_oldest", "error"):
        raise RequestError("truncation must be 'drop_oldest' or 'error'", "truncation")

    tools = body.get("tools") or None
    tool_choice = body.get("tool_choice", "auto")
    warnings = []
    if tool_choice == "none":
        tools = None
    if tools and not spec.chat_template:
        warnings.append("The base model was never trained on tool calling; tools were ignored.")
        tools = None
    dialect = cf.dialect_of(spec)
    if dialect is cf.NANOCHAT and spec.chat_template:
        if tools:
            warnings.append("This nanochat model has no JSON tool calling; tools were ignored.")
            tools = None
        if think:
            warnings.append("This nanochat model has no reasoning mode; enable_thinking was ignored.")
            think = False
    prefill = cf.forced_prefill(tool_choice, tools, dialect) if spec.chat_template else ""

    tmsgs = cf.to_template_messages(messages, dialect if spec.chat_template else cf.SMOL)
    if not spec.chat_template:
        if think:
            warnings.append("The base model has no reasoning mode; enable_thinking was ignored.")
            think = False
        stop = stop + ["\nUser:"]

    def render(msgs):
        if spec.chat_template:
            text = engine.apply_chat_template(msgs, tools=tools, enable_thinking=think)
            segs = cf.template_segments(engine, msgs, text, tools, think)
        else:
            text, segs = cf.base_transcript(msgs)
            if spec.bos:
                text = spec.bos + text
                segs.insert(0, {"kind": "bos", "text": spec.bos, "label": BOS_LABEL})
        if prefill:
            text += prefill
            segs.append({"kind": "prefill", "text": prefill,
                         "label": "Prefill: forces the reply to start as a tool call"})
        return text, segs

    dropped = []
    text, segs = render(tmsgs)
    ids = engine.encode(text)
    while len(ids) + max_tokens > limit and strategy == "drop_oldest":
        # Drop the oldest non-system message, but never the latest one.
        first = 1 if tmsgs and tmsgs[0]["role"] == "system" else 0
        if len(tmsgs) - first <= 1:
            break
        gone = tmsgs.pop(first)
        dropped.append({"role": gone["role"], "content": gone["content"][:300],
                        "tokens": len(engine.encode(gone["content"]))})
        text, segs = render(tmsgs)
        ids = engine.encode(text)

    if len(ids) + max_tokens > limit:
        room = limit - len(ids)
        if strategy == "error" or room < 1:
            raise RequestError(
                f"Prompt is {len(ids)} tokens; with max_tokens={max_tokens} that exceeds "
                f"context_limit={limit}.", "messages", "context_length_exceeded",
                {"prompt_tokens": len(ids), "context_limit": limit})
        warnings.append(f"max_tokens reduced from {max_tokens} to {room} to fit the context window.")
        max_tokens = room
    if dropped:
        warnings.append(f"Dropped {len(dropped)} oldest message(s) to fit context_limit={limit}.")

    prep = Prepared("chat", ids, text, _count(segs, engine), max_tokens, limit, temp, top_p, stop,
                    body.get("seed"), think, tools, prefill, dropped, warnings, tmsgs)
    prep.snapshot_at = _branch_point(engine, ids, text, segs)
    prep.starts_in_reasoning = spec.chat_template and not prefill and text.rstrip().endswith("<think>")
    return prep


def _branch_point(engine, ids, text, segs):
    """Token count of the prompt before the generation prompt, if those tokens are
    exactly a prefix of `ids` (they are when the cut falls on a special token)."""
    if getattr(engine, "trimmable", True):
        return None
    gen = next((s for s in reversed(segs) if s["kind"] == "generation_prompt"), None)
    if not gen or not text.endswith(gen["text"]) and gen["text"] not in text:
        return None
    head = text[:text.rfind(gen["text"])]
    head_ids = engine.encode(head)
    n = len(head_ids)
    return n if 0 < n < len(ids) and ids[:n] == head_ids else None


def prepare_completion(engine, spec, body: dict) -> Prepared:
    prompt = body.get("prompt", "")
    if isinstance(prompt, list):
        if prompt and all(isinstance(x, int) for x in prompt):
            prompt = engine.decode(prompt)
        else:
            prompt = prompt[0] if prompt else ""
    if not isinstance(prompt, str) or not prompt:
        raise RequestError("'prompt' must be a non-empty string", "prompt")
    temp, top_p, stop = _sampling(spec, body, "completion")
    limit, max_tokens = _limits(engine, body, DEFAULT_COMPLETION_MAX_TOKENS)
    n_bos = len(engine.encode(spec.bos)) if spec.bos else 0
    if spec.bos and prompt.startswith(spec.bos):
        prompt = prompt[len(spec.bos):]
    limit -= n_bos                      # room taken by the BOS token
    strategy = body.get("truncation", "truncate_left")
    if strategy not in ("truncate_left", "error"):
        raise RequestError("truncation must be 'truncate_left' or 'error'", "truncation")
    ids = engine.encode(prompt)
    warnings, dropped = [], []
    if len(ids) + max_tokens > limit:
        if strategy == "error":
            raise RequestError(f"Prompt is {len(ids)} tokens; with max_tokens={max_tokens} that "
                               f"exceeds context_limit={limit}.", "prompt", "context_length_exceeded")
        keep = max(1, limit - max_tokens)
        if keep < len(ids):
            dropped.append({"role": "prompt", "tokens": len(ids) - keep,
                            "content": engine.decode(ids[:len(ids) - keep])[:300]})
            warnings.append(f"Removed the first {len(ids) - keep} tokens of the prompt to fit "
                            f"context_limit={limit}.")
            ids = ids[len(ids) - keep:]
        max_tokens = min(max_tokens, limit - len(ids))
    text = engine.decode(ids)
    segs = [{"kind": "prompt", "text": text, "tokens": len(ids), "label": "Raw prompt (no template)"}]
    if n_bos:
        ids, text, limit = add_bos(spec, engine, ids), spec.bos + text, limit + n_bos
        segs.insert(0, {"kind": "bos", "text": spec.bos, "tokens": n_bos, "label": BOS_LABEL})
    return Prepared("completion", ids, text, segs, max_tokens, limit, temp, top_p, stop,
                    body.get("seed"), dropped=dropped, warnings=warnings)

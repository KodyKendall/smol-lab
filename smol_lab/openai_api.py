"""OpenAI-compatible endpoints. Point any OpenAI client at http://localhost:8000/v1.

Standard fields work as usual (messages, temperature, top_p, max_tokens, stop, seed,
stream, logprobs/top_logprobs, tools/tool_choice). Extra request fields:
  enable_thinking   bool, turn <think> reasoning on (or use model "smollm3-think" / "nemotron-think")
  context_limit     int, pretend the context window is this small (to watch truncation)
  truncation        "drop_oldest" | "error"  (chat), "truncate_left" | "error" (completions)
Every response carries an extra "smol_lab" object with the run id and an inspector link;
OpenAI clients ignore unknown fields.
"""
from __future__ import annotations

import json
import time

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, StreamingResponse

from . import chat_format as cf
from .db import RunStore
from .generation import run_generation
from .models import MODELS
from .prepare import Prepared, RequestError, prepare_chat, prepare_completion

router = APIRouter()


def error(status, message, type_="invalid_request_error", param=None, code=None, extra=None):
    body = {"error": {"message": message, "type": type_, "param": param, "code": code}}
    if extra:
        body["error"].update(extra)
    return JSONResponse(body, status_code=status)


def sse(obj) -> str:
    return f"data: {json.dumps(obj)}\n\n"


@router.get("/v1/models")
async def list_models():
    return {"object": "list", "data": [
        {"id": m.id, "object": "model", "created": 1751846400, "owned_by": "smol-lab",
         "description": m.description} for m in MODELS.values()]}


async def _setup(request: Request, body: dict, prepare):
    st = request.app.state
    model_id = body.get("model") or "smollm3"
    if model_id not in MODELS:
        return None, error(404, f"The model '{model_id}' does not exist. Try one of: "
                                f"{', '.join(MODELS)}", param="model", code="model_not_found")
    spec = MODELS[model_id]
    if not st.registry.available(model_id):
        return None, error(404, f"The model '{model_id}' is not downloaded yet. Run: uv run smol-lab-fetch "
                                f"{model_id}", param="model", code="model_not_downloaded")
    try:
        engine = await st.worker.call(st.registry.engine, model_id)
        prep = await st.worker.call(prepare, engine, spec, body)
    except RequestError as e:
        return None, error(400, str(e), param=e.param, code=e.code, extra=e.extra)
    return (st, spec, engine, prep), None


def _job(engine, prep: Prepared, k: int):
    def job(emit, cancel):
        run_generation(engine, prep.prompt_ids, max_tokens=prep.max_tokens,
                       temperature=prep.temperature, top_p=prep.top_p,
                       top_logprobs=max(5, k), stop=prep.stop, seed=prep.seed,
                       emit=emit, cancel=cancel, snapshot_at=prep.snapshot_at)
    return job


def _chat_logprob(tok, k):
    return {"token": tok["text"], "logprob": tok["logprob"], "bytes": list(tok["text"].encode()),
            "top_logprobs": [{"token": t, "logprob": lp, "bytes": list(t.encode())}
                             for _, lp, t in tok["top"][:k]]}


async def _record(st, *, run_id, endpoint, model, stream, body, prep: Prepared, engine,
                  done, output, finish, t_req, ttft, request: Request):
    stats = done.get("stats", {})
    n_prompt, n_out = len(prep.prompt_ids), len(done.get("tokens", []))
    prompt_texts = await st.worker.call(engine.token_texts, prep.prompt_ids)
    per_tok = engine.arch.get("kv_bytes_per_token")
    rec = {
        "id": run_id, "created_at": time.time(), "endpoint": endpoint, "model": model,
        "weights": engine.spec.repo, "stream": stream, "finish_reason": finish,
        "request": body,
        "params": {"temperature": prep.temperature, "top_p": prep.top_p,
                   "max_tokens": prep.max_tokens, "stop": prep.stop, "seed": prep.seed,
                   "enable_thinking": prep.enable_thinking, "context_limit": prep.context_limit,
                   "tools": [t.get("function", {}).get("name") for t in (prep.tools or [])],
                   "prefill": prep.prefill},
        "prompt": {"text": prep.prompt_text, "token_ids": prep.prompt_ids,
                   "token_texts": prompt_texts, "segments": prep.segments,
                   "template_messages": prep.template_messages},
        "context": prep.context_info(engine.arch),
        "dropped": prep.dropped, "warnings": prep.warnings,
        "output": output,
        "tokens": [{"id": t["id"], "text": t["text"], "logprob": t["logprob"],
                    "top": t["top"], "eos": t["eos"], **({"forced": True} if t.get("forced") else {})}
                   for t in done.get("tokens", [])],
        "usage": {"prompt_tokens": n_prompt, "completion_tokens": n_out,
                  "total_tokens": n_prompt + n_out, "cached_tokens": stats.get("cached_tokens", 0)},
        "metrics": {**stats,
                    "ttft_ms": round(ttft * 1000, 1) if ttft else None,
                    "total_ms": round((time.perf_counter() - t_req) * 1000, 1),
                    "kv_cache_mb": round((n_prompt + n_out) * per_tok / 1e6, 1) if per_tok else None},
        "arch": engine.arch,
        "client": request.headers.get("user-agent", ""),
        "preview": (output.get("content") or output.get("text") or "")[:200]
                   or (output.get("tool_calls") and "→ tool call") or "",
    }
    st.store.save(rec)
    return rec


def _smol(run_id, rec, request: Request):
    base = str(request.base_url).rstrip("/")
    return {"run_id": run_id, "inspect_url": f"{base}/#/runs/{run_id}",
            "metrics": rec["metrics"], "warnings": rec["warnings"]}


# =========================================================================== chat

@router.post("/v1/chat/completions")
async def chat_completions(request: Request):
    t_req = time.perf_counter()
    body = await request.json()
    ctx, err = await _setup(request, body, prepare_chat)
    if err:
        return err
    st, spec, engine, prep = ctx
    want_lp, k = bool(body.get("logprobs")), int(body.get("top_logprobs") or 0)
    run_id = RunStore.new_id()
    cid, created = f"chatcmpl-{run_id}", int(time.time())
    job = _job(engine, prep, k)

    splitter = cf.TagSplitter(cf.dialect_of(spec) if spec.chat_template else cf.SMOL,
                              "reasoning" if prep.starts_in_reasoning else "content")
    if prep.prefill:
        splitter.feed(prep.prefill)

    def finish_output(chunks, done):
        parsed = cf.finish_parse(splitter, chunks)
        parsed["raw_text"] = prep.prefill + done.get("text", "")
        finish = "tool_calls" if parsed["tool_calls"] else done.get("finish_reason", "stop")
        return parsed, finish

    if body.get("stream"):
        include_usage = bool((body.get("stream_options") or {}).get("include_usage"))

        def chunk(delta, finish=None, logprobs=None, **extra):
            return sse({"id": cid, "object": "chat.completion.chunk", "created": created,
                        "model": spec.id, "choices": [{"index": 0, "delta": delta,
                        "logprobs": logprobs, "finish_reason": finish}], **extra})

        async def gen():
            yield chunk({"role": "assistant", "content": ""})
            chunks, done, ttft = [], {}, None
            async for ev in st.worker.stream(job):
                if ev["type"] == "error":
                    yield sse({"error": {"message": str(ev["error"]), "type": "server_error"}})
                    return
                if ev["type"] == "done":
                    done = ev
                    continue
                tok = ev["token"]
                if tok is not None and ttft is None:
                    ttft = time.perf_counter() - t_req
                pieces = splitter.feed(ev["delta"]) if ev["delta"] else []
                chunks += pieces
                lp = {"content": [_chat_logprob(tok, k)]} if (want_lp and tok and not tok["eos"]) else None
                for i, (ch, text) in enumerate(pieces):
                    key = "content" if ch == "content" else "reasoning_content"
                    yield chunk({key: text}, logprobs=lp if i == 0 else None)
                if lp and not pieces:
                    yield chunk({}, logprobs=lp)
            for ch, text in splitter.flush():
                chunks.append((ch, text))
                yield chunk({"content" if ch == "content" else "reasoning_content": text})
            output, finish = finish_output(chunks, done)
            if output["tool_calls"]:
                yield chunk({"tool_calls": [{"index": i, **tc} for i, tc in enumerate(output["tool_calls"])]})
            rec = await _record(st, run_id=run_id, endpoint="chat.completions", model=spec.id,
                                stream=True, body=body, prep=prep, engine=engine, done=done,
                                output=output, finish=finish, t_req=t_req, ttft=ttft, request=request)
            yield chunk({}, finish=finish, smol_lab=_smol(run_id, rec, request))
            if include_usage:
                yield sse({"id": cid, "object": "chat.completion.chunk", "created": created,
                           "model": spec.id, "choices": [], "usage": _usage(rec)})
            yield "data: [DONE]\n\n"

        return StreamingResponse(gen(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    # ---- non-streaming
    chunks, done, ttft, lps = [], {}, None, []
    async for ev in st.worker.stream(job):
        if ev["type"] == "error":
            return error(500, str(ev["error"]), "server_error")
        if ev["type"] == "done":
            done = ev
            continue
        tok = ev["token"]
        if tok is not None:
            ttft = ttft or (time.perf_counter() - t_req)
            if want_lp and not tok["eos"]:
                lps.append(_chat_logprob(tok, k))
        if ev["delta"]:
            chunks += splitter.feed(ev["delta"])
    chunks += splitter.flush()
    output, finish = finish_output(chunks, done)
    rec = await _record(st, run_id=run_id, endpoint="chat.completions", model=spec.id, stream=False,
                        body=body, prep=prep, engine=engine, done=done, output=output, finish=finish,
                        t_req=t_req, ttft=ttft, request=request)
    message = {"role": "assistant", "content": output["content"] or (None if output["tool_calls"] else "")}
    if output["reasoning"]:
        message["reasoning_content"] = output["reasoning"]
    if output["tool_calls"]:
        message["tool_calls"] = output["tool_calls"]
    return {"id": cid, "object": "chat.completion", "created": created, "model": spec.id,
            "choices": [{"index": 0, "message": message,
                         "logprobs": {"content": lps} if want_lp else None, "finish_reason": finish}],
            "usage": _usage(rec), "smol_lab": _smol(run_id, rec, request)}


def _usage(rec):
    u = rec["usage"]
    return {"prompt_tokens": u["prompt_tokens"], "completion_tokens": u["completion_tokens"],
            "total_tokens": u["total_tokens"],
            "prompt_tokens_details": {"cached_tokens": u["cached_tokens"]}}


# =========================================================================== completions

@router.post("/v1/completions")
async def completions(request: Request):
    t_req = time.perf_counter()
    body = await request.json()
    body.setdefault("model", "smollm3-base")
    ctx, err = await _setup(request, body, prepare_completion)
    if err:
        return err
    st, spec, engine, prep = ctx
    k = int(body.get("logprobs") or 0)          # legacy API: logprobs is an int (top-k)
    echo = bool(body.get("echo"))
    run_id = RunStore.new_id()
    cid, created = f"cmpl-{run_id}", int(time.time())
    job = _job(engine, prep, k)

    def legacy_lp(tok, offset):
        return {"tokens": [tok["text"]], "token_logprobs": [tok["logprob"]],
                "top_logprobs": [{t: lp for _, lp, t in tok["top"][:k]}], "text_offset": [offset]}

    if body.get("stream"):
        def chunk(text, finish=None, logprobs=None, **extra):
            return sse({"id": cid, "object": "text_completion", "created": created, "model": spec.id,
                        "choices": [{"index": 0, "text": text, "logprobs": logprobs,
                                     "finish_reason": finish}], **extra})

        async def gen():
            done, ttft, offset = {}, None, len(prep.prompt_text) if echo else 0
            if echo:
                yield chunk(prep.prompt_text)
            async for ev in st.worker.stream(job):
                if ev["type"] == "error":
                    yield sse({"error": {"message": str(ev["error"]), "type": "server_error"}})
                    return
                if ev["type"] == "done":
                    done = ev
                    continue
                tok = ev["token"]
                if tok is not None and ttft is None:
                    ttft = time.perf_counter() - t_req
                lp = legacy_lp(tok, offset) if (k and tok and not tok["eos"]) else None
                if ev["delta"] or lp:
                    yield chunk(ev["delta"], logprobs=lp)
                offset += len(ev["delta"])
            output = {"text": done.get("text", ""), "raw_text": done.get("text", "")}
            rec = await _record(st, run_id=run_id, endpoint="completions", model=spec.id, stream=True,
                                body=body, prep=prep, engine=engine, done=done, output=output,
                                finish=done.get("finish_reason"), t_req=t_req, ttft=ttft, request=request)
            yield chunk("", finish=done.get("finish_reason"), smol_lab=_smol(run_id, rec, request))
            yield "data: [DONE]\n\n"

        return StreamingResponse(gen(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    done, ttft, toks = {}, None, []
    async for ev in st.worker.stream(job):
        if ev["type"] == "error":
            return error(500, str(ev["error"]), "server_error")
        if ev["type"] == "done":
            done = ev
        elif ev["token"] is not None:
            ttft = ttft or (time.perf_counter() - t_req)
    text = done.get("text", "")
    output = {"text": text, "raw_text": text}
    rec = await _record(st, run_id=run_id, endpoint="completions", model=spec.id, stream=False,
                        body=body, prep=prep, engine=engine, done=done, output=output,
                        finish=done.get("finish_reason"), t_req=t_req, ttft=ttft, request=request)
    logprobs = None
    if k:
        offset, logprobs = (len(prep.prompt_text) if echo else 0), {
            "tokens": [], "token_logprobs": [], "top_logprobs": [], "text_offset": []}
        for t in done.get("tokens", []):
            if t["eos"]:
                continue
            one = legacy_lp(t, offset)
            for key in logprobs:
                logprobs[key] += one[key]
            offset += len(t["text"])
    return {"id": cid, "object": "text_completion", "created": created, "model": spec.id,
            "choices": [{"index": 0, "text": (prep.prompt_text if echo else "") + text,
                         "logprobs": logprobs, "finish_reason": done.get("finish_reason")}],
            "usage": _usage(rec), "smol_lab": _smol(run_id, rec, request)}

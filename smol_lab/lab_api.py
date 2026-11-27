"""Lab endpoints: the things a normal chat API hides."""
from __future__ import annotations

import json
import os

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from .engine import read_arch
from .models import MODELS, is_downloaded, resolve_repo
from .openai_api import error
from .prepare import RequestError, prepare_chat, prepare_completion
from .tools import TOOLS, call_tool

router = APIRouter(prefix="/api")


def _arch_from_disk(repo):
    try:
        with open(os.path.join(resolve_repo(repo), "config.json")) as f:
            return read_arch(json.load(f))
    except Exception:
        return None


@router.get("/models")
async def models(request: Request):
    st = request.app.state
    loaded = set(st.registry.loaded())
    out = []
    for m in MODELS.values():
        downloaded = is_downloaded(m.repo)
        out.append({"id": m.id, "repo": m.repo, "stage": m.stage, "description": m.description,
                    "chat_template": m.chat_template, "think": m.think, "defaults": m.defaults,
                    "downloaded": downloaded, "loaded": (m.weights_of or m.id) in loaded,
                    "arch": _arch_from_disk(m.repo) if downloaded else None})
    return {"models": out}


async def _engine(request, model_id):
    st = request.app.state
    if model_id not in MODELS:
        raise RequestError(f"unknown model '{model_id}'", "model")
    return st, MODELS[model_id], await st.worker.call(st.registry.engine, model_id)


@router.post("/tokenize")
async def tokenize(request: Request):
    body = await request.json()
    try:
        st, spec, engine = await _engine(request, body.get("model", "smollm3"))
    except RequestError as e:
        return error(400, str(e), param=e.param)
    text = body.get("text", "")

    def work():
        ids = engine.encode(text)
        return {"model": spec.id, "count": len(ids), "characters": len(text),
                "bytes": len(text.encode()),
                "tokens": [{"id": i, "text": t, "bytes": b} for i, t, b in
                           zip(ids, engine.token_texts(ids), engine.token_bytes(ids))]}
    return await st.worker.call(work)


@router.post("/render")
async def render(request: Request):
    """Show exactly what the model would see for a request, without generating."""
    body = await request.json()
    try:
        st, spec, engine = await _engine(request, body.get("model", "smollm3"))
        prepare = prepare_completion if "prompt" in body and "messages" not in body else prepare_chat

        def work():
            p = prepare(engine, spec, body)
            return {"model": spec.id, "kind": p.kind, "text": p.prompt_text,
                    "tokens": [{"id": i, "text": t} for i, t in
                               zip(p.prompt_ids, engine.token_texts(p.prompt_ids))],
                    "segments": p.segments, "context": p.context_info(engine.arch),
                    "dropped": p.dropped, "warnings": p.warnings,
                    "params": {"temperature": p.temperature, "top_p": p.top_p,
                               "max_tokens": p.max_tokens, "enable_thinking": p.enable_thinking,
                               "stop": p.stop, "prefill": p.prefill},
                    "arch": engine.arch}
        return await st.worker.call(work)
    except RequestError as e:
        return error(400, str(e), param=e.param, code=e.code, extra=e.extra)


@router.post("/next_token")
async def next_token(request: Request):
    """The model's probability distribution over the very next token."""
    body = await request.json()
    try:
        st, spec, engine = await _engine(request, body.get("model", "smollm3-base"))
    except RequestError as e:
        return error(400, str(e), param=e.param)
    text, k = body.get("text", ""), max(1, min(int(body.get("top_k", 20)), 100))
    if not text:
        return error(400, "'text' must not be empty", param="text")
    temperature = float(body.get("temperature", 1.0))

    def work():
        ids = engine.encode(text)
        out = engine.next_token(ids, top_k=k, temperature=temperature,
                                sample=bool(body.get("sample")))
        return {"model": spec.id, "prompt_tokens": len(ids), "temperature": temperature,
                **out, "stats": engine.last_stats}
    return await st.worker.call(work)


@router.post("/score")
async def score(request: Request):
    """How surprised is the model by this exact text? Per-token log-probabilities
    (teacher forcing), plus the loss and perplexity pretraining is all about."""
    import math
    body = await request.json()
    try:
        st, spec, engine = await _engine(request, body.get("model", "smollm3-base"))
    except RequestError as e:
        return error(400, str(e), param=e.param)
    text = body.get("text", "")
    max_tokens = 2048

    def work():
        ids = engine.encode(text)
        if len(ids) < 2:
            raise RequestError("'text' must be at least 2 tokens", "text")
        if len(ids) > max_tokens:
            raise RequestError(f"'text' is {len(ids)} tokens; the limit is {max_tokens}", "text")
        s = engine.score(ids)
        texts = engine.token_texts(ids)
        toks = [{"id": ids[0], "text": texts[0], "logprob": None, "prob": None, "rank": None,
                 "best": None}]
        for i, (lp, best, rank) in enumerate(zip(s["logprobs"], s["best"], s["rank"]), start=1):
            toks.append({"id": ids[i], "text": texts[i], "logprob": lp, "prob": math.exp(lp),
                         "rank": rank, "best": engine.decode([best])})
        lps = s["logprobs"]
        loss = -sum(lps) / len(lps)
        return {"model": spec.id, "count": len(ids), "tokens": toks,
                "loss_nats": loss, "bits_per_token": loss / math.log(2),
                "perplexity": math.exp(loss), "total_logprob": sum(lps),
                "top1_accuracy": sum(1 for r in s["rank"] if r == 0) / len(lps)}
    try:
        return await st.worker.call(work)
    except RequestError as e:
        return error(400, str(e), param=e.param)


@router.get("/runs")
async def runs(request: Request, limit: int = 50, offset: int = 0):
    return {"runs": request.app.state.store.list(min(limit, 500), offset)}


@router.get("/runs/{run_id}")
async def run(request: Request, run_id: str):
    rec = request.app.state.store.get(run_id)
    return rec if rec else JSONResponse({"error": {"message": "run not found"}}, status_code=404)


@router.delete("/runs")
async def clear_runs(request: Request):
    return {"deleted": request.app.state.store.clear()}


@router.get("/tools")
async def tools():
    return {"tools": TOOLS}


@router.post("/tools/call")
async def tools_call(request: Request):
    body = await request.json()
    import asyncio
    result = await asyncio.to_thread(call_tool, body.get("name", ""), body.get("arguments", {}))
    return {"name": body.get("name"), "result": result}

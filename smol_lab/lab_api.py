"""Lab endpoints: the things a normal chat API hides."""
from __future__ import annotations

import json
import os

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from .engine import read_arch
from .models import FAMILY_NAMES, MODELS, is_downloaded, resolve_repo
from .openai_api import error
from .prepare import RequestError, add_bos, prepare_chat, prepare_completion
from .tools import available_tools, call_tool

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
                    "label": m.label, "revision": m.revision, "family": m.family,
                    "family_name": FAMILY_NAMES.get(m.family, m.family),
                    "random_init": m.random_init, "chat_template": m.chat_template, "think": m.think, "defaults": m.defaults,
                    "downloaded": downloaded, "loaded": (m.weights_of or m.id) in loaded,
                    "arch": _arch_from_disk(m.repo) if downloaded else None})
    return {"models": out}


async def _engine(request, model_id, light=False):
    """light=True: only the tokenizer is needed (don't load the weights)."""
    st = request.app.state
    if model_id not in MODELS:
        raise RequestError(f"unknown model '{model_id}'", "model")
    if not st.registry.available(model_id):
        raise RequestError(f"model '{model_id}' is not downloaded yet: run `uv run smol-lab-fetch {model_id}`",
                           "model", "model_not_downloaded")
    get = st.registry.tokenizer if light else st.registry.engine
    return st, MODELS[model_id], await st.worker.call(get, model_id)


@router.post("/tokenize")
async def tokenize(request: Request):
    body = await request.json()
    try:
        st, spec, engine = await _engine(request, body.get("model", "smollm3"), light=True)
    except RequestError as e:
        return error(400, str(e), param=e.param)
    text = body.get("text", "")

    def work():
        ids = engine.encode(text)
        specials = getattr(engine, "special_ids", set())
        pieces = engine.tok.convert_ids_to_tokens(ids) if hasattr(engine, "tok") else [None] * len(ids)
        return {"model": spec.id, "count": len(ids), "characters": len(text),
                "bytes": len(text.encode()),
                "tokens": [{"id": i, "text": t, "bytes": b, "piece": p, "special": i in specials}
                           for i, t, b, p in zip(ids, engine.token_texts(ids), engine.token_bytes(ids), pieces)]}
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
        ids = add_bos(spec, engine, engine.encode(text))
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
        ids = add_bos(spec, engine, engine.encode(text))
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
    return {"tools": available_tools()}


@router.post("/tools/call")
async def tools_call(request: Request):
    body = await request.json()
    import asyncio
    result = await asyncio.to_thread(call_tool, body.get("name", ""), body.get("arguments", {}))
    return {"name": body.get("name"), "result": result}


# =========================================================================== inside the model
# Tokenizer internals, embeddings and the forward pass, layer by layer (see inside.py).

async def _inside(request, default_model, fn, light=False):
    from . import inside
    body = await request.json() if request.method == "POST" else dict(request.query_params)
    try:
        st, spec, engine = await _engine(request, body.get("model", default_model), light)
    except RequestError as e:
        return error(400, str(e), param=e.param)
    try:
        out = await st.worker.call(fn, inside, engine, body)
    except (ValueError, KeyError) as e:
        return error(400, str(e))
    return {"model": spec.id, **out}


@router.get("/vocab")
async def vocab(request: Request):
    """Tokenizer facts: vocabulary size, merges, special tokens, the split regex."""
    return await _inside(request, "smollm3", lambda I, e, b: I.vocab_info(e), light=True)


@router.post("/vocab/lookup")
async def vocab_lookup(request: Request):
    """Token id <-> token: {"ids": [...]}, {"text": "hello"}, {"around": 1234}."""
    return await _inside(request, "smollm3", lambda I, e, b: I.lookup(
        e, ids=b.get("ids"), text=b.get("text"), around=b.get("around")), light=True)


@router.post("/bpe")
async def bpe(request: Request):
    """Replay the tokenizer step by step: pre-tokenization, then each BPE merge."""
    def fn(I, e, b):
        text = b.get("text", "")
        if not text or len(text) > 2000:
            raise ValueError("'text' must be 1-2000 characters")
        return I.bpe_trace(e, text)
    return await _inside(request, "smollm3", fn, light=True)


@router.post("/embeddings")
async def embeddings(request: Request):
    """The embedding vector of each token of `text` (input or output matrix)."""
    return await _inside(request, "smollm3", lambda I, e, b: I.embeddings_for_text(
        e, b.get("text", ""), b.get("matrix", "input")))


@router.post("/neighbors")
async def neighbors_(request: Request):
    """Nearest tokens to a word's embedding (cosine similarity over the whole vocabulary)."""
    def fn(I, e, b):
        k = max(1, min(int(b.get("k", 12)), 50))
        if b.get("id") is not None:
            v = I.rows(e, [int(b["id"])], b.get("matrix", "input"))[0]
            return {"neighbors": I.neighbors(e, v, k, b.get("matrix", "input"), exclude={int(b["id"])})}
        return I.analogy(e, [b.get("word", "")], [], k, b.get("matrix", "input"))
    return await _inside(request, "smollm3", fn)


@router.post("/analogy")
async def analogy(request: Request):
    """Vector arithmetic: e.g. plus=["king", "woman"], minus=["man"]."""
    return await _inside(request, "smollm3", lambda I, e, b: I.analogy(
        e, [w for w in b.get("plus", []) if w], [w for w in b.get("minus", []) if w],
        max(1, min(int(b.get("k", 12)), 50)), b.get("matrix", "input")))


@router.post("/project")
async def project(request: Request):
    """2D PCA map of a list of words' embedding vectors, plus their cosine similarities."""
    return await _inside(request, "smollm3", lambda I, e, b: I.project(
        e, [w for w in b.get("words", []) if w][:80], b.get("matrix", "input")))


@router.post("/trace")
async def trace(request: Request):
    """One forward pass, layer by layer, with the logit lens at every layer."""
    return await _inside(request, "smollm3-base", lambda I, e, b: I.trace(
        e, b.get("text", ""), max(1, min(int(b.get("top_k", 5)), 20))))


@router.post("/attention")
async def attention(request: Request):
    """All heads' attention weights in one attention layer."""
    return await _inside(request, "smollm3-base", lambda I, e, b: I.attention(
        e, b.get("text", ""), int(b.get("layer", 0))))

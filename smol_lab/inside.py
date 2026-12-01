"""What's inside: the tokenizer's rules, the embedding matrix, and one forward pass,
layer by layer. Everything here reads the real weights and the real tokenizer files;
nothing is simulated except where it says so (the BPE replay is checked against the
real tokenizer's output).

All functions take an MLXEngine and must run on the worker thread.
"""
from __future__ import annotations

import json
import math
from types import SimpleNamespace
import os
import re

from .engine import _byte_decoder

MAX_TRACE_TOKENS = 128
MAX_ATTN_TOKENS = 96


# =========================================================================== tokenizer

def _tokjson(engine) -> dict:
    """tokenizer.json, plus lookup tables built from it (cached on the engine)."""
    if getattr(engine, "_tok_info", None) is None:
        with open(os.path.join(engine.path, "tokenizer.json")) as f:
            j = json.load(f)
        m = j["model"]
        merges = [tuple(x) if isinstance(x, list) else tuple(x.split(" ", 1)) for x in m.get("merges", [])]
        ranks = {pair: i for i, pair in enumerate(merges)}
        made_by = {}
        for i, (a, b) in enumerate(merges):
            made_by.setdefault(a + b, i)
        added = sorted(j.get("added_tokens", []), key=lambda t: -len(t["content"]))
        split = j.get("pre_tokenizer") or {}
        regex = None
        for p in split.get("pretokenizers", [split]):
            if p.get("type") == "Split":
                regex = (p.get("pattern") or {}).get("Regex")
        engine._tok_info = {
            "type": m.get("type"), "vocab": m.get("vocab", {}), "ranks": ranks, "made_by": made_by,
            "n_merges": len(merges), "ignore_merges": bool(m.get("ignore_merges")),
            "byte_fallback": bool(m.get("byte_fallback")), "added": added, "regex": regex,
            "added_re": re.compile("|".join(re.escape(t["content"]) for t in added)) if added else None,
        }
    return engine._tok_info


def _piece_bytes(piece: str) -> bytes | None:
    dec = _byte_decoder()
    if all(ch in dec for ch in piece):
        return bytes(dec[ch] for ch in piece)
    return None


def _show(piece: str) -> str:
    """Human-readable text of a byte-level piece (partial UTF-8 shows as �)."""
    b = _piece_bytes(piece)
    return b.decode("utf-8", errors="replace") if b is not None else piece


def _bpe(piece: str, info: dict, max_steps: int = 200):
    """Replay byte-level BPE on one pre-token: start from single bytes and repeatedly
    merge the adjacent pair that was learned earliest (lowest merge rank)."""
    vocab, ranks = info["vocab"], info["ranks"]
    if info["ignore_merges"] and piece in vocab:
        return [piece], [{"parts": [piece], "rule": "already in the vocabulary: used whole"}]
    parts = list(piece)
    steps = [{"parts": parts[:], "rule": "start: one symbol per byte"}]
    for _ in range(max_steps):
        best = None
        for i in range(len(parts) - 1):
            r = ranks.get((parts[i], parts[i + 1]))
            if r is not None and (best is None or r < best[0]):
                best = (r, parts[i], parts[i + 1])
        if best is None:
            break
        r, a, b = best
        new, i = [], 0
        while i < len(parts):
            if i < len(parts) - 1 and parts[i] == a and parts[i + 1] == b:
                new.append(a + b)
                i += 2
            else:
                new.append(parts[i])
                i += 1
        parts = new
        steps.append({"parts": parts[:], "merged": [a, b], "rank": r})
    return parts, steps


def bpe_trace(engine, text: str) -> dict:
    """The tokenizer's three stages for `text`: special tokens, pre-tokenization (a
    regex splits text into word-like pieces), then BPE merges inside each piece."""
    info = _tokjson(engine)
    pre = engine.tok.backend_tokenizer.pre_tokenizer
    chunks, pos = [], 0
    if info["added_re"]:
        for m in info["added_re"].finditer(text):
            if m.start() > pos:
                chunks.append(("text", text[pos:m.start()], pos))
            chunks.append(("added", m.group(0), m.start()))
            pos = m.end()
    if pos < len(text):
        chunks.append(("text", text[pos:], pos))

    pieces, ids = [], []
    vocab = info["vocab"]
    added_ids = {t["content"]: t["id"] for t in info["added"]}
    for kind, chunk, base in chunks:
        if kind == "added":
            tid = added_ids[chunk]
            ids.append(tid)
            pieces.append({"kind": "added", "text": chunk, "start": base, "end": base + len(chunk),
                           "special": tid in engine.special_ids,
                           "tokens": [{"id": tid, "piece": chunk, "text": chunk}], "steps": []})
            continue
        for piece, (s, e) in (pre.pre_tokenize_str(chunk) if pre else [(chunk, (0, len(chunk)))]):
            parts, steps = _bpe(piece, info)
            toks = [{"id": vocab.get(p), "piece": p, "text": _show(p)} for p in parts]
            ids += [t["id"] for t in toks]
            for st in steps:
                st["shown"] = [_show(p) for p in st["parts"]]
                if "merged" in st:
                    st["merged_shown"] = [_show(p) for p in st["merged"]]
            pieces.append({"kind": "text", "text": text[base + s:base + e], "piece": piece,
                           "start": base + s, "end": base + e, "tokens": toks, "steps": steps})
    real = engine.encode(text)
    return {"pieces": pieces, "ids": ids, "real_ids": real, "matches": ids == real,
            "regex": info["regex"], "ignore_merges": info["ignore_merges"], "n_merges": info["n_merges"]}


def vocab_info(engine) -> dict:
    info = _tokjson(engine)
    specials = [{"id": t["id"], "text": t["content"], "special": t["special"]}
                for t in sorted(info["added"], key=lambda t: t["id"])]
    shown = [t for t in specials if not re.search(r"reserved|SPECIAL_\d{2,}", t["text"]) or t["id"] < 16]
    E = embed_matrix_info(engine)
    return {"model": engine.spec.id, "family": engine.spec.family,
            "vocab_size": engine.arch.get("vocab_size"), "type": info["type"],
            "merges": info["n_merges"], "base_vocab": len(info["vocab"]), "added_tokens": len(specials),
            "ignore_merges": info["ignore_merges"], "byte_fallback": info["byte_fallback"],
            "regex": info["regex"], "named_specials": shown[:60], "embeddings": E}


def _kind(piece, tid, engine, info):
    if tid in engine.special_ids:
        return "special"
    if any(t["id"] == tid for t in info["added"]):
        return "added"
    if len(piece) == 1 and _piece_bytes(piece) is not None:
        return "byte"
    return "merge"


def lookup(engine, ids=None, text=None, around=None, n_around=8) -> dict:
    """Token id <-> token. `ids`: explicit ids; `text`: a string to find as one token;
    `around`: an id whose neighbors in the vocabulary we list."""
    info = _tokjson(engine)
    V = engine.arch.get("vocab_size") or len(info["vocab"])
    found = None
    if text is not None:
        # The vocabulary stores byte-level pieces: a leading space is "Ġ", newline "Ċ".
        enc = engine.encode(text)
        found = {"query": text, "ids": enc, "single_token": len(enc) == 1}
        ids = list(ids or []) + enc
    if around is not None:
        a = max(0, min(int(around), V - 1))
        ids = list(ids or []) + list(range(max(0, a - n_around), min(V, a + n_around + 1)))
    ids = [int(i) for i in (ids or []) if 0 <= int(i) < V][:400]
    pieces = engine.tok.convert_ids_to_tokens(ids)
    rows = []
    for tid, piece in zip(ids, pieces):
        piece = piece if piece is not None else ""
        b = _piece_bytes(piece)
        rows.append({"id": tid, "piece": piece, "text": engine.decode([tid]),
                     "bytes": b.hex(" ") if b is not None else piece.encode().hex(" "),
                     "kind": _kind(piece, tid, engine, info),
                     "merge_rank": info["made_by"].get(piece)})
    return {"rows": rows, "found": found, "vocab_size": V}


# =========================================================================== embeddings

def _parts(engine):
    """(inner model, embedding table, final norm, output head or None if tied, kind)."""
    m = engine.model
    if getattr(m, "model_type", None) == "nanochat":         # your own nanochat runs
        from .nanochat_mlx import norm
        return m, m.transformer.wte, norm, m.lm_head, "nanochat"
    if hasattr(m, "backbone"):                               # Nemotron-H
        b = m.backbone
        return b, b.embeddings, b.norm_f, m.lm_head, "nemotron_h"
    return m.model, m.model.embed_tokens, m.model.norm, getattr(m, "lm_head", None), "llama"


def _logits(engine, h):
    _, embed, _, head, kind = _parts(engine)
    if kind == "nanochat":
        return engine.model.head(h)                          # includes the logit soft-cap
    return embed.as_linear(h) if head is None else head(h)


def embed_matrix_info(engine) -> dict:
    if engine.model is None:                     # tokenizer-only engine: read the config
        a, q = engine.arch, engine.config.get("quantization") or {}
        V, D, bits = a.get("vocab_size"), a.get("hidden_size"), q.get("bits")
        per = (bits / 8 if bits else 2)
        return {"rows": V, "dims": D, "quantized_bits": bits, "group_size": q.get("group_size"),
                "tied": a.get("tied_embeddings"), "bytes": V * D * per,
                "output_bytes": 0 if a.get("tied_embeddings") else V * D * per}
    _, embed, _, head, _ = _parts(engine)
    w = embed.weight
    V = w.shape[0]
    D = engine.arch.get("hidden_size")
    bits = getattr(embed, "bits", None)
    return {"rows": V, "dims": D, "quantized_bits": bits, "group_size": getattr(embed, "group_size", None),
            "tied": head is None,
            "bytes": V * D * (bits / 8 if bits else 2),
            "output_bytes": 0 if head is None else V * D * ((getattr(head, "bits", None) or 16) / 8)}


def rows(engine, ids, matrix: str = "input"):
    """Rows of the embedding matrix (input: token -> vector) or of the output matrix
    (vector -> token scores). Dequantized to float32."""
    import mlx.core as mx
    _, embed, _, head, _ = _parts(engine)
    idx = ids if isinstance(ids, mx.array) else mx.array(list(ids))
    if matrix == "output" and head is not None:
        if hasattr(head, "scales"):
            biases = head.biases[idx] if getattr(head, "biases", None) is not None else None
            r = mx.dequantize(head.weight[idx], head.scales[idx], biases, head.group_size, head.bits)
        else:
            r = head.weight[idx]
    else:
        r = embed(idx)
    return r.astype(mx.float32)


def word_vectors(engine, words, matrix="input", space=True):
    """One vector per word: its token's row, or the mean of its tokens' rows."""
    import mlx.core as mx
    out = []
    for w in words:
        ids = engine.encode((" " + w) if space and not w.startswith(" ") else w)
        if not ids:
            continue
        v = rows(engine, ids, matrix).mean(axis=0)
        out.append({"word": w, "ids": ids, "pieces": engine.token_texts(ids), "vec": v})
    return out


def neighbors(engine, query, k=12, matrix="input", exclude=()):
    """Nearest vocabulary rows to `query` by cosine similarity, over the whole
    vocabulary (in chunks, so the full float matrix never sits in memory)."""
    import mlx.core as mx
    q = query / (mx.linalg.norm(query) + 1e-8)
    V = _parts(engine)[1].weight.shape[0]
    skip = set(exclude) | set(engine.special_ids)
    cand = []
    for s in range(0, V, 8192):
        ids = mx.arange(s, min(V, s + 8192))
        R = rows(engine, ids, matrix)
        sims = (R @ q) / (mx.linalg.norm(R, axis=1) + 1e-8)
        kk = min(k + len(skip) + 4, sims.shape[0])
        top = mx.argpartition(-sims, kth=kk - 1)[:kk]
        mx.eval(top, sims)
        cand += [(float(sims[i].item()), s + int(i)) for i in top.tolist()]
    cand = [c for c in sorted(cand, reverse=True) if c[1] not in skip][:k]
    texts = engine.token_texts([i for _, i in cand])
    return [{"id": i, "text": t, "cos": round(c, 4)} for (c, i), t in zip(cand, texts)]


def vector_stats(v) -> dict:
    import mlx.core as mx
    a = v.astype(mx.float32)
    return {"norm": float(mx.linalg.norm(a).item()), "mean": float(a.mean().item()),
            "std": float(mx.sqrt(((a - a.mean()) ** 2).mean()).item()),
            "min": float(a.min().item()), "max": float(a.max().item())}


def embeddings_for_text(engine, text, matrix="input", max_tokens=32) -> dict:
    import mlx.core as mx
    ids = engine.encode(text)[:max_tokens]
    if not ids:
        return {"tokens": [], "matrix": embed_matrix_info(engine)}
    R = rows(engine, ids, matrix)
    norms = mx.linalg.norm(R, axis=1, keepdims=True)
    cos = (R / (norms + 1e-8)) @ (R / (norms + 1e-8)).T
    texts = engine.token_texts(ids)
    toks = []
    for i, (tid, t) in enumerate(zip(ids, texts)):
        v = R[i]
        top = mx.argsort(-mx.abs(v))[:8].tolist()
        toks.append({"id": tid, "text": t, "stats": vector_stats(v),
                     "vector": [round(x, 4) for x in v.tolist()],
                     "top_dims": [[d, round(float(v[d].item()), 4)] for d in top]})
    return {"tokens": toks, "cos": [[round(x, 3) for x in row] for row in cos.tolist()],
            "matrix": embed_matrix_info(engine), "which": matrix}


def project(engine, words, matrix="input") -> dict:
    """2D map of words: principal components of their embedding vectors (PCA)."""
    import numpy as np
    wv = word_vectors(engine, words, matrix)
    if len(wv) < 3:
        raise ValueError("give at least 3 words")
    X = np.stack([np.array(w["vec"].tolist(), dtype=np.float64) for w in wv])
    Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)      # direction, not length
    Xc = Xn - Xn.mean(axis=0)
    U, S, _ = np.linalg.svd(Xc, full_matrices=False)
    coords = U[:, :2] * S[:2]
    var = (S ** 2) / max((S ** 2).sum(), 1e-12)
    cos = Xn @ Xn.T
    return {"points": [{"word": w["word"], "pieces": w["pieces"], "ids": w["ids"],
                        "x": float(c[0]), "y": float(c[1]) if len(c) > 1 else 0.0}
                       for w, c in zip(wv, coords)],
            "explained": [float(v) for v in var[:2]],
            "cos": [[round(float(x), 3) for x in row] for row in cos], "which": matrix}


def analogy(engine, plus, minus, k=12, matrix="input") -> dict:
    """vector(plus[0]) - vector(minus[0]) + vector(plus[1]) ... -> nearest tokens."""
    import mlx.core as mx
    P, M = word_vectors(engine, plus, matrix), word_vectors(engine, minus, matrix)
    if not P:
        raise ValueError("give at least one word to add")
    unit = lambda v: v / (mx.linalg.norm(v) + 1e-8)
    q = sum(unit(w["vec"]) for w in P) - (sum(unit(w["vec"]) for w in M) if M else 0)
    used = {i for w in P + M for i in w["ids"]}
    return {"neighbors": neighbors(engine, q, k, matrix, exclude=used),
            "terms": [{"word": w["word"], "pieces": w["pieces"], "sign": s}
                      for s, ws in (("+", P), ("-", M)) for w in ws]}


# =========================================================================== forward pass

def _forward(engine, ids, stop_at=None):
    """Run the model one block at a time. Yields (index, kind, hidden_state) after the
    embedding lookup (index -1) and after every layer; stops before layer `stop_at`
    and returns that layer's input instead."""
    import mlx.core as mx
    inner, embed, norm, head, kind = _parts(engine)
    if kind == "nanochat":
        for idx, h in engine.model.layer_states(mx.array(ids)[None], stop_at=stop_at):
            if idx == "input":
                yield stop_at - 1, "input", h
            else:
                yield idx, "embedding" if idx == -1 else "attention+mlp", h
        return
    h = embed(mx.array(ids)[None])
    if kind == "nemotron_h":
        from mlx_lm.models import nemotron_h as nh
        amask, smask = nh.create_attention_mask(h, None), nh.create_ssm_mask(h, None)
    else:
        from mlx_lm.models.base import create_attention_mask
        amask = create_attention_mask(h, None)
    yield -1, "embedding", h
    for i, layer in enumerate(inner.layers):
        if stop_at is not None and i == stop_at:
            return
        if kind == "nemotron_h":
            t = layer.block_type
            h = layer(h, mask=amask if t == "*" else smask, cache=None)
            yield i, {"M": "mamba", "*": "attention", "-": "mlp"}[t], h
        else:
            h = layer(h, amask, cache=None)
            yield i, "attention+mlp", h


def layer_kinds(engine) -> list[dict]:
    inner, _, _, _, kind = _parts(engine)
    out = []
    for i, layer in enumerate(inner.layers):
        if kind == "nanochat":
            out.append({"index": i, "kind": "attention+mlp", "rope": True})
        elif kind == "nemotron_h":
            t = {"M": "mamba", "*": "attention", "-": "mlp"}[layer.block_type]
            out.append({"index": i, "kind": t, "rope": False if t == "attention" else None})
        else:
            rope = type(layer.self_attn.rope).__name__ != "NoPE"
            out.append({"index": i, "kind": "attention+mlp", "rope": rope})
    return out


def trace(engine, text, top_k=5) -> dict:
    """The logit lens: after every layer, apply the final norm + output head to the
    hidden state and read off what the model would predict if it stopped there."""
    import mlx.core as mx
    from .prepare import add_bos
    _, _, norm, _, _ = _parts(engine)
    ids = engine.encode(text)
    if not ids:
        raise ValueError("'text' must not be empty")
    ids = add_bos(engine.spec, engine, ids[-MAX_TRACE_TOKENS + 1:] if engine.spec.bos else ids[-MAX_TRACE_TOKENS:])
    texts = engine.token_texts(ids)
    states, grid, prev = [], [], None
    final_top = None
    hs = list(_forward(engine, ids))
    # The final prediction, from the last state: used to follow when it "appears".
    last_logits = _logits(engine, norm(hs[-1][2][0, -1:]))[0].astype(mx.float32)
    final_id = int(mx.argmax(last_logits).item())
    full = engine.model(mx.array(ids)[None])[0, -1].astype(mx.float32)
    check = float(mx.max(mx.abs(full - last_logits)).item())
    for idx, kind, h in hs:
        hh = h[0]
        logits = _logits(engine, norm(hh)).astype(mx.float32)          # [P, V]
        lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        top1 = mx.argmax(lp, axis=-1)
        top1_p = mx.exp(mx.take_along_axis(lp, top1[:, None], axis=-1)[:, 0])
        last = lp[-1]
        k = min(top_k, last.shape[0])
        tk = mx.argpartition(-last, kth=k - 1)[:k]
        mx.eval(top1, top1_p, tk)
        p_final = float(mx.exp(last[final_id]).item())
        rank_final = int((last > last[final_id]).sum().item())
        v = hh[-1].astype(mx.float32)
        nrm = float(mx.linalg.norm(v).item())
        change = None
        if prev is not None:
            change = float((mx.linalg.norm(v - prev) / (mx.linalg.norm(prev) + 1e-8)).item())
        prev = v
        t1 = top1.tolist()
        t1t = engine.token_texts(t1)
        grid.append([[a, t, round(float(p), 3)] for a, t, p in zip(t1, t1t, top1_p.tolist())])
        tops = sorted(((int(i), float(mx.exp(last[i]).item())) for i in tk.tolist()), key=lambda r: -r[1])
        states.append({"index": idx, "kind": kind, "norm": round(nrm, 2),
                       "change": round(change, 3) if change is not None else None,
                       "p_final": p_final, "rank_final": rank_final,
                       "top": [{"id": i, "text": engine.decode([i]), "p": p} for i, p in tops]})
    return {"tokens": [{"id": i, "text": t} for i, t in zip(ids, texts)],
            "states": states, "grid": grid, "final": {"id": final_id, "text": engine.decode([final_id])},
            "check_max_abs_diff": check, "layers": layer_kinds(engine), "arch": engine.arch}


def attention(engine, text, layer: int) -> dict:
    """Attention weights of every head in one attention layer: for each token (row),
    how much it reads from each earlier token (column). Recomputed from the layer's
    own query/key projections on the real hidden states."""
    import mlx.core as mx
    from .prepare import add_bos
    inner, _, _, _, kind = _parts(engine)
    ids = engine.encode(text)[-MAX_ATTN_TOKENS:]
    if ids and engine.spec.bos:
        ids = add_bos(engine.spec, engine, ids[1 - MAX_ATTN_TOKENS:])
    if not ids:
        raise ValueError("'text' must not be empty")
    if not 0 <= layer < len(inner.layers):
        raise ValueError("no such layer")
    x = None
    for idx, _, h in _forward(engine, ids, stop_at=layer):
        x = h
    blk = inner.layers[layer]
    L = len(ids)
    if kind == "nanochat":
        q, k, scale = engine.model.attention_qk(layer, x)
        H, KV, rope = q.shape[1], k.shape[1], True
        attn = SimpleNamespace(scale=scale)
    elif kind == "nemotron_h":
        if blk.block_type != "*":
            raise ValueError(f"layer {layer} is a {'Mamba' if blk.block_type == 'M' else 'MLP'} layer; "
                             "it has no attention weights")
        attn, xn, rope = blk.mixer, blk.norm(x), None
        H, KV = attn.num_heads, attn.num_key_value_heads
    else:
        attn, xn = blk.self_attn, blk.input_layernorm(x)
        rope = None if type(attn.rope).__name__ == "NoPE" else attn.rope
        H, KV = attn.n_heads, attn.n_kv_heads
    if kind != "nanochat":
        q = attn.q_proj(xn).reshape(1, L, H, -1).transpose(0, 2, 1, 3)
        k = attn.k_proj(xn).reshape(1, L, KV, -1).transpose(0, 2, 1, 3)
        if rope is not None:
            q, k = rope(q), rope(k)
    k = mx.repeat(k, H // KV, axis=1)                    # grouped-query attention
    scores = (q.astype(mx.float32) * attn.scale) @ k.astype(mx.float32).transpose(0, 1, 3, 2)
    causal = mx.tril(mx.ones((L, L), dtype=mx.bool_))
    scores = mx.where(causal, scores, -mx.inf)
    w = mx.softmax(scores, axis=-1)[0]                   # [H, L, L]
    ent = -(w * mx.log(w + 1e-12)).sum(axis=-1).mean(axis=-1) / math.log(2)
    mx.eval(w, ent)
    return {"layer": layer, "heads": H, "kv_heads": KV, "rope": rope is not None,
            "tokens": [{"id": i, "text": t} for i, t in zip(ids, engine.token_texts(ids))],
            "weights": [[[round(v, 3) for v in row] for row in head] for head in w.tolist()],
            "entropy_bits": [round(e, 2) for e in ent.tolist()]}

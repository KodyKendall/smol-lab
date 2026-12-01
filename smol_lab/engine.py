"""MLX inference engine for one model.

Kept deliberately small and explicit, because it is part of what the lab teaches:
  * tokens in, tokens out: everything here works on token ids
  * every generated token comes with its log-probability and the top-k alternatives
  * a prefix (KV) cache: a request that shares a prefix with the previous one only
    pays for the new tokens ("cached_tokens" in the metrics)
  * hybrid models (Nemotron-H): Mamba-2 layers keep one running state instead of one
    entry per token, so the cache can't be cut back to an earlier point. We keep
    snapshots of it at the points a chat is likely to come back to instead.

All methods must be called from a single thread (see worker.py).
"""
from __future__ import annotations

import json
import os
import time

from .models import ModelSpec, resolve_repo


def read_arch(config: dict) -> dict:
    """Architecture facts that matter for teaching (and for context-window memory)."""
    layers = config.get("num_hidden_layers")
    heads = config.get("num_attention_heads")
    kv_heads = config.get("num_key_value_heads", heads)
    hidden = config.get("hidden_size")
    head_dim = config.get("head_dim") or (hidden // heads if hidden and heads else None)
    nope = config.get("no_rope_layers")
    arch = {
        "layers": layers,
        "attention_heads": heads,
        "kv_heads": kv_heads,
        "head_dim": head_dim,
        "hidden_size": hidden,
        "vocab_size": config.get("vocab_size"),
        "max_context": config.get("max_position_embeddings"),
        # Layers without rotary position embeddings ("NoPE"); SmolLM3 skips RoPE every 4th layer.
        "nope_layers": (len(nope) - sum(nope)) if isinstance(nope, list) else None,
    }
    pattern = config.get("hybrid_override_pattern")   # Nemotron-H: "M" Mamba-2, "*" attention, "-" MLP
    attn_layers = layers
    if pattern:
        attn_layers = pattern.count("*")
        arch.update({
            "layer_pattern": pattern,
            "attention_layers": attn_layers,
            "mamba_layers": pattern.count("M"),
            "mlp_layers": pattern.count("-"),
            "positional_encoding": "none (attention layers have no RoPE; Mamba layers carry order)",
        })
        mh, md, n = config.get("mamba_num_heads"), config.get("mamba_head_dim"), config.get("ssm_state_size")
        if mh and md and n:
            conv_dim = mh * md + 2 * config.get("n_groups", 1) * n
            per_layer = (config.get("conv_kernel", 4) - 1) * conv_dim + mh * md * n
            arch["mamba_state_bytes"] = pattern.count("M") * per_layer * 2   # fixed, any context length
    else:
        arch["attention_layers"] = layers
    arch["tied_embeddings"] = config.get("tie_word_embeddings", config.get("model_type") != "nemotron_h")
    if attn_layers and kv_heads and head_dim:
        # K and V, per attention layer, per KV head, per dimension, 2 bytes (16-bit activations).
        arch["kv_bytes_per_token"] = 2 * attn_layers * kv_heads * head_dim * 2
    return arch


_BYTE_DECODER = None


def _byte_decoder() -> dict:
    """Inverse of GPT-2's bytes_to_unicode table used by byte-level BPE tokenizers."""
    global _BYTE_DECODER
    if _BYTE_DECODER is None:
        bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) \
            + list(range(ord("®"), ord("ÿ") + 1))
        cs, n = bs[:], 0
        for b in range(256):
            if b not in bs:
                bs.append(b)
                cs.append(256 + n)
                n += 1
        _BYTE_DECODER = {chr(c): b for b, c in zip(bs, cs)}
    return _BYTE_DECODER


def random_model(path: str, seed: int = 0, std: float = 0.02):
    """SmolLM3's architecture with untrained weights, built from `path`'s config.

    Mirrors the usual transformers init: every matrix ~ Normal(0, initializer_range),
    norm scales = 1. (nanotron's exact init differs in details; the behavior, near-uniform
    next-token probabilities, is the same.) Quantized to 8-bit like the other models.
    """
    import copy
    from pathlib import Path

    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten, tree_unflatten
    from mlx_lm.utils import _get_classes, load_config, load_tokenizer

    config = copy.deepcopy(load_config(Path(path)))
    config.pop("quantization", None)
    config.pop("quantization_config", None)
    std = config.get("initializer_range", std)
    model_class, args_class = _get_classes(config)
    model = model_class(args_class.from_dict(config))
    mx.random.seed(seed)
    params = []
    for name, p in tree_flatten(model.parameters()):
        if "norm" in name:
            params.append((name, mx.ones(p.shape, dtype=mx.bfloat16)))
        else:
            params.append((name, (mx.random.normal(p.shape) * std).astype(mx.bfloat16)))
    model.update(tree_unflatten(params))
    nn.quantize(model, group_size=64, bits=8)
    mx.eval(model.parameters())
    model.eval()
    return model, load_tokenizer(Path(path), eos_token_ids=config.get("eos_token_id"))


class TokenizerMixin:
    """Text <-> token ids. Needs self.tok (a Hugging Face tokenizer)."""

    def encode(self, text: str) -> list[int]:
        return self.tok.encode(text, add_special_tokens=False)

    def decode(self, ids: list[int]) -> str:
        return self.tok.decode(ids, skip_special_tokens=False)

    def token_texts(self, ids: list[int]) -> list[str]:
        return self.tok.batch_decode([[i] for i in ids], skip_special_tokens=False)

    def token_bytes(self, ids: list[int]) -> list[str]:
        """Raw bytes of each token as hex. Byte-level BPE tokens can be *parts* of a
        UTF-8 character (an emoji is often 3-4 tokens), which decode alone as '�'."""
        dec = _byte_decoder()
        out = []
        for piece in self.tok.convert_ids_to_tokens(ids):
            if all(ch in dec for ch in piece):
                out.append(" ".join(f"{dec[ch]:02x}" for ch in piece))
            else:                                   # special token like <|im_start|>
                out.append(" ".join(f"{b:02x}" for b in piece.encode()))
        return out


class TokenizerEngine(TokenizerMixin):
    """Only a model's tokenizer and config: the tokenizer pages don't need its weights
    (a 9B model is 9 GB of memory just to count tokens)."""
    model = None

    def __init__(self, spec: ModelSpec):
        from transformers import AutoTokenizer
        from .chat_format import dialect_of
        self.spec = spec
        self.dialect = dialect_of(spec)
        self.path = resolve_repo(spec.repo)
        self.tok = AutoTokenizer.from_pretrained(self.path)
        self.special_ids = {i for i, t in self.tok.added_tokens_decoder.items() if t.special}
        with open(os.path.join(self.path, "config.json")) as f:
            self.config = json.load(f)
        self.arch = read_arch(self.config)


class MLXEngine(TokenizerMixin):
    def __init__(self, spec: ModelSpec):
        from mlx_lm import load
        from mlx_lm.models.cache import make_prompt_cache

        from mlx_lm.models.cache import can_trim_prompt_cache
        from .chat_format import dialect_of

        self.spec = spec
        self.dialect = dialect_of(spec)
        self.path = resolve_repo(spec.repo)
        if spec.family.startswith("nanochat"):
            from . import nanochat_mlx  # noqa: F401  registers model_type "nanochat" with mlx_lm
        if spec.random_init:
            self.model, wrapper = random_model(self.path)
        else:
            self.model, wrapper = load(self.path)
        self.tok = wrapper._tokenizer            # the Hugging Face tokenizer
        self.eos_ids = set(wrapper.eos_token_ids)
        self.cache = make_prompt_cache(self.model)
        self.cached: list[int] = []              # token ids currently held in the KV cache
        self.trimmable = can_trim_prompt_cache(self.cache)   # False for Mamba layers
        self.snaps: list = []                    # (tokens, saved cache state), newest first
        self.special_ids = {i for i, t in self.tok.added_tokens_decoder.items() if t.special}
        with open(os.path.join(self.path, "config.json")) as f:
            self.arch = read_arch(json.load(f))
        self.last_stats: dict = {}

    # ------------------------------------------------------------------ chat template
    def apply_chat_template(self, messages, *, tools=None, enable_thinking=False) -> str:
        if self.dialect.name == "nemotron":
            # Nemotron reads "/think" or "/no_think" from the system prompt (the template
            # strips the flag out again) and takes tools as standard OpenAI definitions.
            flag = "/think" if enable_thinking else "/no_think"
            msgs = [dict(m) for m in messages]
            if msgs and msgs[0]["role"] == "system":
                msgs[0]["content"] = (msgs[0]["content"] + " " + flag).strip()
            else:
                msgs.insert(0, {"role": "system", "content": flag})
            return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                                **({"tools": tools} if tools else {}))
        kw = {"xml_tools": [json.dumps(t) for t in tools]} if tools else {}
        return self.tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
            enable_thinking=enable_thinking, **kw)

    # ------------------------------------------------------------------ KV cache
    def _sync_cache(self, tokens: list[int], snapshot_at: int | None = None) -> tuple[list[int], int]:
        """Keep the longest cached prefix shared with `tokens`; return (tokens to feed, reused)."""
        from mlx_lm.models.cache import make_prompt_cache, trim_prompt_cache
        n = 0
        for a, b in zip(self.cached, tokens):
            if a != b:
                break
            n += 1
        n = min(n, len(tokens) - 1)               # always feed at least one token
        if len(self.cached) > n:
            if self.trimmable:
                trim_prompt_cache(self.cache, len(self.cached) - n)
            else:
                # A Mamba state can't be rewound: go back to the longest snapshot the new
                # prompt starts with, or read everything again.
                fits = [sn for sn in self.snaps
                        if len(sn[0]) < len(tokens) and tokens[:len(sn[0])] == sn[0]]
                best = max(fits, key=lambda sn: len(sn[0]), default=None)
                if best:
                    self._restore(best)
                    n = len(best[0])
                else:
                    self.cache, n = make_prompt_cache(self.model), 0
        self.cached = list(tokens[:n])
        reused = n
        if not self.trimmable and snapshot_at and n < snapshot_at < len(tokens):
            self._prefill(tokens[n:snapshot_at])
            self.cached = list(tokens[:snapshot_at])
            self._snapshot()
            n = snapshot_at
        return tokens[n:], reused

    def _offset(self):
        for c in self.cache:                      # Mamba layers don't count tokens
            off = getattr(c, "offset", None)
            if off is not None:
                return off
        return None

    def _record_cache(self, fed: list[int], ok: bool):
        """`fed` is every token the model consumed: the prompt plus every generated
        token, including a final end-of-sequence one (generation is pipelined, so each
        yielded token was already fed). Attention caches are trimmed back to `keep`
        by the caller; a Mamba cache keeps the extra token."""
        from mlx_lm.models.cache import make_prompt_cache
        off = self._offset()
        if not ok or off is None or off != len(fed):
            self.cache, self.cached = make_prompt_cache(self.model), []
            return
        self.cached = list(fed)

    def reset_cache(self):
        self._record_cache([], ok=False)
        self.snaps = []

    MAX_SNAPSHOTS = 4

    def _snapshot(self):
        """Save the whole cache (Mamba states + attention KV). Arrays are immutable
        values in MLX, so keeping references (and slices of the KV buffers) is a copy."""
        import mlx.core as mx
        from mlx_lm.models.cache import ArraysCache, KVCache
        saved = []
        for c in self.cache:
            if type(c) is KVCache:
                k, v, off = c.state
                saved.append(("kv", (k[..., :off, :], v[..., :off, :], off) if k is not None else None))
            elif type(c) is ArraysCache:
                arrays, lp, lengths = c.state
                saved.append(("arrays", (list(arrays), lp, lengths)))
            else:
                return
        mx.eval([st[:2] for kind, st in saved if kind == "kv" and st] +
                [st[0] for kind, st in saved if kind == "arrays"])
        toks = list(self.cached)
        self.snaps = [(toks, saved)] + [sn for sn in self.snaps if sn[0] != toks]
        del self.snaps[self.MAX_SNAPSHOTS:]

    def _restore(self, snap):
        toks, saved = snap
        for c, (kind, st) in zip(self.cache, saved):
            if kind == "kv":
                c.keys, c.values, c.offset = st if st else (None, None, 0)
            else:
                c.state = (list(st[0]), st[1], st[2])
        self.cached = list(toks)

    def _prefill(self, tokens, step=2048):
        import mlx.core as mx
        for i in range(0, len(tokens), step):
            self.model(mx.array(tokens[i:i + step])[None], cache=self.cache)
            mx.eval([c.state for c in self.cache])

    def score(self, ids: list[int]) -> dict:
        """Teacher forcing: the log-probability the model assigns to each actual
        next token of `ids`. This is exactly the quantity pretraining optimizes:
        the training loss is the average of -log p(actual next token)."""
        import mlx.core as mx
        logits = self.model(mx.array(ids)[None])[0, :-1, :].astype(mx.float32)
        lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        target = mx.array(ids[1:])
        tok_lp = mx.take_along_axis(lp, target[:, None], axis=-1)[:, 0]
        best = mx.argmax(lp, axis=-1)
        rank = (lp > tok_lp[:, None]).sum(axis=-1)      # 0 = model's top guess
        return {"logprobs": tok_lp.tolist(), "best": best.tolist(), "rank": rank.tolist()}

    def next_token(self, prompt_ids: list[int], *, top_k: int = 20, temperature: float = 1.0,
                   sample: bool = False) -> dict:
        """The full next-token distribution, exactly: raw probabilities and the
        probabilities after temperature, computed over the whole vocabulary."""
        import mlx.core as mx

        captured = {}
        gen = self.generate(prompt_ids, max_tokens=1, temperature=0.0, top_p=1.0,
                            top_logprobs=0, _capture=captured)
        try:
            next(gen)
        finally:
            gen.close()
        lp = captured["lp"]
        t = max(float(temperature), 1e-4)
        lt = lp / t
        lt = lt - mx.logsumexp(lt)
        k = min(top_k, lp.shape[0])
        idx = mx.argpartition(-lp, kth=k - 1)[:k]
        rows = sorted(zip(idx.tolist(), lp[idx].tolist(), lt[idx].tolist()), key=lambda r: -r[1])
        out = {"top": [{"id": i, "text": self.decode([i]), "logprob": a, "prob": float(mx.exp(mx.array(a))),
                        "prob_t": float(mx.exp(mx.array(b)))} for i, a, b in rows],
               "entropy_bits": float(-(mx.exp(lp) * lp).sum() / mx.log(mx.array(2.0)))}
        out["top_mass"] = sum(r["prob"] for r in out["top"])
        out["top_mass_t"] = sum(r["prob_t"] for r in out["top"])
        if sample:
            sid = int(mx.random.categorical(lt).item())
            out["sampled"] = {"id": sid, "text": self.decode([sid]),
                              "prob": float(mx.exp(lp[sid])), "prob_t": float(mx.exp(lt[sid]))}
        return out

    # ------------------------------------------------------------------ generation
    def generate(self, prompt_ids: list[int], *, max_tokens: int, temperature: float,
                 top_p: float, top_logprobs: int = 5, seed: int | None = None,
                 _capture: dict | None = None, snapshot_at: int | None = None):
        """Yield one dict per generated token:
             {"id", "logprob", "top": [[id, logprob], ...], "eos": bool}
        Log-probabilities are from the model's raw distribution (before temperature/top-p).
        Stats for the call are left in self.last_stats when the generator finishes or closes.
        """
        import mlx.core as mx
        from mlx_lm.generate import generate_step
        from mlx_lm.sample_utils import make_sampler

        if not prompt_ids:
            raise ValueError("empty prompt")
        if seed is not None:
            mx.random.seed(seed)
        t0 = time.perf_counter()
        feed, reused = self._sync_cache(prompt_ids, snapshot_at)
        prefilled = len(prompt_ids) - reused   # includes tokens read before a snapshot
        sampler = make_sampler(temp=temperature, top_p=top_p if temperature > 0 else 0.0)
        mx.reset_peak_memory()
        t_first = t_last = None
        gen_ids: list[int] = []
        ok = True
        # nanochat chat models call a calculator mid-answer; the engine runs it and forces
        # the result into the sequence (see nanochat_tools.py).
        tool = None
        if self.spec.family.startswith("nanochat") and self.spec.chat_template:
            from .nanochat_tools import Calculator
            tool = Calculator(self)
        try:
            while True:
                forced = None
                steps = generate_step(mx.array(feed), self.model, max_tokens=max_tokens - len(gen_ids),
                                      sampler=sampler, prompt_cache=self.cache)
                try:
                    for tok_id, logprobs in steps:
                        tok_id = int(tok_id)
                        t_last = time.perf_counter()
                        if t_first is None:
                            t_first = t_last
                        lp = logprobs.reshape(-1)
                        if _capture is not None:
                            _capture["lp"] = lp
                        top = []
                        if top_logprobs > 0:
                            k = min(top_logprobs, lp.shape[0])
                            idx = mx.argpartition(-lp, kth=k - 1)[:k]
                            top = sorted(zip(idx.tolist(), lp[idx].tolist()), key=lambda p: -p[1])
                        gen_ids.append(tok_id)
                        eos = tok_id in self.eos_ids
                        yield {"id": tok_id, "logprob": lp[tok_id].item(), "top": top, "eos": eos}
                        if eos:
                            break
                        forced = tool(tok_id) if tool else None
                        if forced:
                            break
                finally:
                    steps.close()
                if not forced:
                    break
                # Generation is pipelined, so the cache may already hold the last token or not:
                # note exactly what it holds, then feed the forced tokens on top of it.
                fed = prompt_ids + gen_ids
                off = self._offset()
                if off is None or off > len(fed):
                    from mlx_lm.models.cache import make_prompt_cache
                    self.cache, self.cached = make_prompt_cache(self.model), []
                else:
                    self.cached = fed[:off]
                for f in forced:
                    if len(gen_ids) >= max_tokens:
                        break
                    gen_ids.append(f)
                    yield {"id": f, "logprob": 0.0, "top": [], "eos": False, "forced": True}
                if len(gen_ids) >= max_tokens:
                    break
                feed, _ = self._sync_cache(prompt_ids + gen_ids)
        except GeneratorExit:
            raise
        except BaseException:
            ok = False
            raise
        finally:
            self._record_cache(prompt_ids + gen_ids, ok)
            t_end = time.perf_counter()
            n = len(gen_ids)
            prefill_s = (t_first - t0) if t_first else None
            decode_s = (t_last - t_first) if (t_first and t_last and n > 1) else None
            self.last_stats = {
                "prompt_tokens": len(prompt_ids),
                "cached_tokens": reused,
                "prefilled_tokens": prefilled,
                "completion_tokens": n,
                "prefill_ms": round(prefill_s * 1000, 1) if prefill_s else None,
                "prefill_tps": round(prefilled / prefill_s, 1) if prefill_s else None,
                "decode_tps": round((n - 1) / decode_s, 1) if decode_s else None,
                "engine_ms": round((t_end - t0) * 1000, 1),
                "peak_memory_gb": round(mx.get_peak_memory() / 1e9, 2),
            }

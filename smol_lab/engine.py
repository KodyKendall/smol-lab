"""MLX inference engine for one model.

Kept deliberately small and explicit, because it is part of what the lab teaches:
  * tokens in, tokens out: everything here works on token ids
  * every generated token comes with its log-probability and the top-k alternatives
  * a prefix (KV) cache: a request that shares a prefix with the previous one only
    pays for the new tokens ("cached_tokens" in the metrics)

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
    if layers and kv_heads and head_dim:
        # K and V, per layer, per KV head, per dimension, 2 bytes (16-bit activations).
        arch["kv_bytes_per_token"] = 2 * layers * kv_heads * head_dim * 2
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


class MLXEngine:
    def __init__(self, spec: ModelSpec):
        from mlx_lm import load
        from mlx_lm.models.cache import make_prompt_cache

        self.spec = spec
        self.path = resolve_repo(spec.repo)
        self.model, wrapper = load(self.path)
        self.tok = wrapper._tokenizer            # the Hugging Face tokenizer
        self.eos_ids = set(wrapper.eos_token_ids)
        self.cache = make_prompt_cache(self.model)
        self.cached: list[int] = []              # token ids currently held in the KV cache
        with open(os.path.join(self.path, "config.json")) as f:
            self.arch = read_arch(json.load(f))
        self.last_stats: dict = {}

    # ------------------------------------------------------------------ tokenizer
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

    def apply_chat_template(self, messages, *, tools=None, enable_thinking=False) -> str:
        kw = {"xml_tools": [json.dumps(t) for t in tools]} if tools else {}
        return self.tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
            enable_thinking=enable_thinking, **kw)

    # ------------------------------------------------------------------ KV cache
    def _sync_cache(self, tokens: list[int]) -> tuple[list[int], int]:
        """Keep the longest cached prefix shared with `tokens`; return (tokens to feed, reused)."""
        from mlx_lm.models.cache import trim_prompt_cache
        n = 0
        for a, b in zip(self.cached, tokens):
            if a != b:
                break
            n += 1
        n = min(n, len(tokens) - 1)               # always feed at least one token
        if len(self.cached) > n:
            trim_prompt_cache(self.cache, len(self.cached) - n)
        self.cached = list(tokens[:n])
        return tokens[n:], n

    def _record_cache(self, ids: list[int], ok: bool):
        """Generation is pipelined, so the cache can be a token ahead of what we saw."""
        from mlx_lm.models.cache import make_prompt_cache, trim_prompt_cache
        off = getattr(self.cache[0], "offset", None)
        if not ok or off is None:
            self.cache, self.cached = make_prompt_cache(self.model), []
            return
        if off > len(ids):
            trim_prompt_cache(self.cache, off - len(ids))
            off = len(ids)
        self.cached = list(ids[:off])

    def reset_cache(self):
        self._record_cache([], ok=False)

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
                 _capture: dict | None = None):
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
        feed, reused = self._sync_cache(prompt_ids)
        sampler = make_sampler(temp=temperature, top_p=top_p if temperature > 0 else 0.0)
        mx.reset_peak_memory()
        t0 = time.perf_counter()
        t_first = t_last = None
        gen_ids: list[int] = []
        ok = True
        try:
            for tok_id, logprobs in generate_step(mx.array(feed), self.model,
                                                  max_tokens=max_tokens, sampler=sampler,
                                                  prompt_cache=self.cache):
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
                "prefilled_tokens": len(feed),
                "completion_tokens": n,
                "prefill_ms": round(prefill_s * 1000, 1) if prefill_s else None,
                "prefill_tps": round(len(feed) / prefill_s, 1) if prefill_s else None,
                "decode_tps": round((n - 1) / decode_s, 1) if decode_s else None,
                "engine_ms": round((t_end - t0) * 1000, 1),
                "peak_memory_gb": round(mx.get_peak_memory() / 1e9, 2),
            }

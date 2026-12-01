"""nanochat's GPT in MLX, so checkpoints trained with github.com/karpathy/nanochat run in smol-lab.

A faithful port of nanochat/gpt.py (inference only). Compared with a textbook GPT it has:
  * rotary position embeddings (base 100k, rotated by -theta), then QK-norm, with q and k scaled by 1.2
  * RMSNorm without learnable weights; relu(x)^2 in the MLP; no biases; untied wte / lm_head
  * "smear": each token's embedding gets a gated copy of the previous token's embedding mixed in
  * per-layer scalars: x = resid_lambda[i] * x + x0_lambda[i] * x0 (x0 = the normalized embedding)
  * value embeddings (ResFormer) on alternating layers: v += 3*sigmoid(gate(x[:12])) * ve[token]
  * "backout": the residual at layer n_layer//2 is partly subtracted before the final norm
  * logits are soft-capped: 15 * tanh(logits / 15)

Importing this module registers it as mlx_lm model type "nanochat", so `mlx_lm.load` reads a
converted folder (config.json + model.safetensors, see tools/convert_nanochat.py) like any other.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.base import BaseModelArgs
from mlx_lm.models.cache import KVCache


@dataclass
class ModelArgs(BaseModelArgs):
    model_type: str = "nanochat"
    sequence_len: int = 2048
    vocab_size: int = 32768
    n_layer: int = 12
    n_head: int = 6
    n_kv_head: int = 6
    n_embd: int = 768
    window_pattern: str = "L"
    padded_vocab_size: int | None = None
    rope_theta: float = 100000.0
    softcap: float = 15.0


def has_ve(i: int, n_layer: int) -> bool:
    return i % 2 == (n_layer - 1) % 2


def norm(x):
    # Weightless RMSNorm. torch's F.rms_norm defaults eps to the dtype's machine epsilon
    # (2^-7 in bfloat16, which is what training ran in), so we do the same.
    eps = 2.0 ** -7 if x.dtype == mx.bfloat16 else 2.0 ** -10 if x.dtype == mx.float16 else 1.1920929e-07
    return mx.fast.rms_norm(x, None, eps)


def window_sizes(a: ModelArgs) -> list[int]:
    long_w = a.sequence_len
    short_w = -(-long_w // 4 // 128) * 128
    pat = a.window_pattern.upper()
    w = [long_w if pat[i % len(pat)] == "L" else short_w for i in range(a.n_layer)]
    w[-1] = long_w
    return w


class TokenCache(KVCache):
    """Layer 0's KV cache, which also remembers the token ids it holds. The smear step needs
    the previous token's embedding, and keeping ids (not embeddings) means trimming the
    cache back to any earlier point stays exact."""

    def __init__(self):
        super().__init__()
        self.tokens = mx.zeros((1, 0), dtype=mx.int32)

    def add_tokens(self, ids):
        self.tokens = mx.concatenate([self.tokens[:, :self.offset], ids.astype(mx.int32)], axis=1)

    def trim(self, n):
        n = super().trim(n)
        self.tokens = self.tokens[:, :self.offset]
        return n


class Attention(nn.Module):
    def __init__(self, a: ModelArgs, i: int):
        super().__init__()
        self.n_head, self.n_kv_head = a.n_head, a.n_kv_head
        self.head_dim = a.n_embd // a.n_head
        self.c_q = nn.Linear(a.n_embd, a.n_head * self.head_dim, bias=False)
        self.c_k = nn.Linear(a.n_embd, a.n_kv_head * self.head_dim, bias=False)
        self.c_v = nn.Linear(a.n_embd, a.n_kv_head * self.head_dim, bias=False)
        self.c_proj = nn.Linear(a.n_embd, a.n_embd, bias=False)
        self.ve_gate_channels = 12
        if has_ve(i, a.n_layer):
            self.ve_gate = nn.Linear(self.ve_gate_channels, a.n_kv_head, bias=False)
        self.rope_theta = a.rope_theta

    def __call__(self, x, ve, mask, cache):
        B, T, _ = x.shape
        q = self.c_q(x).reshape(B, T, self.n_head, self.head_dim).transpose(0, 2, 1, 3)
        k = self.c_k(x).reshape(B, T, self.n_kv_head, self.head_dim).transpose(0, 2, 1, 3)
        v = self.c_v(x).reshape(B, T, self.n_kv_head, self.head_dim).transpose(0, 2, 1, 3)
        if ve is not None:
            ve = ve.reshape(B, T, self.n_kv_head, self.head_dim).transpose(0, 2, 1, 3)
            gate = 3 * mx.sigmoid(self.ve_gate(x[..., :self.ve_gate_channels]))   # (B, T, H)
            v = v + gate.transpose(0, 2, 1)[..., None] * ve
        offset = cache.offset if cache is not None else 0
        # nanochat rotates by -theta (y1 = x1 cos + x2 sin); scale=-1 negates the angle.
        q = mx.fast.rope(q, self.head_dim, traditional=False, base=self.rope_theta, scale=-1.0, offset=offset)
        k = mx.fast.rope(k, self.head_dim, traditional=False, base=self.rope_theta, scale=-1.0, offset=offset)
        q, k = norm(q) * 1.2, norm(k) * 1.2
        if cache is not None:
            k, v = cache.update_and_fetch(k, v)
        y = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.head_dim ** -0.5, mask=mask)
        return self.c_proj(y.transpose(0, 2, 1, 3).reshape(B, T, -1))


class MLP(nn.Module):
    def __init__(self, a: ModelArgs):
        super().__init__()
        self.c_fc = nn.Linear(a.n_embd, 4 * a.n_embd, bias=False)
        self.c_proj = nn.Linear(4 * a.n_embd, a.n_embd, bias=False)

    def __call__(self, x):
        return self.c_proj(mx.square(nn.relu(self.c_fc(x))))


class Block(nn.Module):
    def __init__(self, a: ModelArgs, i: int):
        super().__init__()
        self.attn = Attention(a, i)
        self.mlp = MLP(a)

    def __call__(self, x, ve, mask, cache):
        x = x + self.attn(norm(x), ve, mask, cache)
        return x + self.mlp(norm(x))


class Transformer(nn.Module):
    def __init__(self, a: ModelArgs, vocab: int):
        super().__init__()
        self.wte = nn.Embedding(vocab, a.n_embd)
        self.h = [Block(a, i) for i in range(a.n_layer)]


class Model(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.model_type = args.model_type
        vocab = args.padded_vocab_size or args.vocab_size
        self.transformer = Transformer(args, vocab)
        self.lm_head = nn.Linear(args.n_embd, vocab, bias=False)
        self.resid_lambdas = mx.ones((args.n_layer,))
        self.x0_lambdas = mx.zeros((args.n_layer,))
        self.smear_gate = nn.Linear(24, 1, bias=False)
        self.smear_lambda = mx.zeros((1,))
        self.backout_lambda = mx.zeros((1,))
        kv_dim = args.n_kv_head * (args.n_embd // args.n_head)
        # keyed "l1", "l3", ...: purely numeric keys would be read back as a list
        self.value_embeds = {f"l{i}": nn.Embedding(vocab, kv_dim)
                             for i in range(args.n_layer) if has_ve(i, args.n_layer)}
        self.windows = window_sizes(args)

    @property
    def layers(self):
        return self.transformer.h

    def make_cache(self):
        return [TokenCache()] + [KVCache() for _ in range(self.args.n_layer - 1)]

    def _mask(self, T, offset, window, dtype):
        total = offset + T
        if window >= total - 1:              # the window covers everything: plain causal
            return "causal" if T > 1 else None
        q = mx.arange(offset, total)[:, None]
        k = mx.arange(total)[None]
        ok = (k <= q) & (q - k <= window)
        return mx.where(ok, mx.array(0, dtype), mx.array(-mx.inf, dtype))

    def _embed(self, inputs, cache=None):
        """Token embeddings, normalized, with the previous token's embedding smeared in."""
        T = inputs.shape[1]
        offset = cache[0].offset if cache is not None else 0
        x = norm(self.transformer.wte(inputs))
        prev = x[:, :-1] if T > 1 else None
        if cache is not None and offset > 0:
            first_prev = norm(self.transformer.wte(cache[0].tokens[:, offset - 1:offset]))
            prev = first_prev if prev is None else mx.concatenate([first_prev, prev], axis=1)
            start = 0
        else:
            start = 1
        if prev is not None:
            cur = x[:, start:]
            gate = self.smear_lambda.astype(x.dtype) * mx.sigmoid(self.smear_gate(cur[..., :24]))
            x = mx.concatenate([x[:, :start], cur + gate * prev], axis=1) if start else cur + gate * prev
        if cache is not None:
            cache[0].add_tokens(inputs)
        return x

    def layer_states(self, inputs, cache=None, stop_at=None):
        """Yield (index, hidden state): -1 after the embedding, then after each block.
        The last block's state already has the "backout" subtracted, so the final norm and
        head turn it into exactly the model's logits. With stop_at=i, the last thing yielded
        is ("input", the residual stream as block i receives it) and iteration stops."""
        T = inputs.shape[1]
        offset = cache[0].offset if cache is not None else 0
        x = self._embed(inputs, cache)
        yield -1, x
        x0 = x
        n = self.args.n_layer
        x_backout = None
        for i, block in enumerate(self.transformer.h):
            x = self.resid_lambdas[i].astype(x.dtype) * x + self.x0_lambdas[i].astype(x.dtype) * x0
            if i == stop_at:
                yield "input", x
                return
            ve = self.value_embeds[f"l{i}"](inputs) if f"l{i}" in self.value_embeds else None
            mask = self._mask(T, offset, self.windows[i], x.dtype)
            x = block(x, ve, mask, cache[i] if cache is not None else None)
            if i == n // 2:
                x_backout = x
            if i == n - 1 and x_backout is not None:
                x = x - self.backout_lambda.astype(x.dtype) * x_backout
            yield i, x

    def head(self, h):
        """Output head on an already-normalized state: logits, soft-capped like training."""
        logits = self.lm_head(h)[..., :self.args.vocab_size].astype(mx.float32)
        c = self.args.softcap
        return c * mx.tanh(logits / c)

    def attention_qk(self, layer: int, x):
        """Queries and keys of one block, exactly as attention computes them, from the
        block's input `x`: (q, k, scale), each shaped [B, heads, T, head_dim]."""
        a = self.transformer.h[layer].attn
        B, T, _ = x.shape
        xn = norm(x)
        q = a.c_q(xn).reshape(B, T, a.n_head, a.head_dim).transpose(0, 2, 1, 3)
        k = a.c_k(xn).reshape(B, T, a.n_kv_head, a.head_dim).transpose(0, 2, 1, 3)
        q = mx.fast.rope(q, a.head_dim, traditional=False, base=a.rope_theta, scale=-1.0, offset=0)
        k = mx.fast.rope(k, a.head_dim, traditional=False, base=a.rope_theta, scale=-1.0, offset=0)
        return norm(q) * 1.2, norm(k) * 1.2, a.head_dim ** -0.5

    def __call__(self, inputs, cache=None, **_):
        h = None
        for _i, h in self.layer_states(inputs, cache):
            pass
        return self.head(norm(h))

    def sanitize(self, weights):
        import re
        return {re.sub(r"^value_embeds\.(\d+)\.", r"value_embeds.l\1.", k.removeprefix("_orig_mod.")): v
                for k, v in weights.items()}


# Make `mlx_lm.load` find this architecture by its model_type.
sys.modules.setdefault("mlx_lm.models.nanochat", sys.modules[__name__])

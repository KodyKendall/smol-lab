"""Convert nanochat checkpoints (PyTorch .pt + tiktoken tokenizer) into folders smol-lab can load.

Run it with nanochat's own Python (it needs torch and tiktoken, which smol-lab doesn't):

    ~/SoftEngineering/nanochat/.venv/bin/python tools/convert_nanochat.py \
        ~/.cache/nanochat/base_checkpoints/d12 --out ~/models

Each checkpoint step becomes ~/models/nanochat-<tag>-step<NNNNNN>/ with
  config.json        model_type "nanochat" (see smol_lab/nanochat_mlx.py) + HF-style arch keys
  model.safetensors  weights: matrices and embeddings in bfloat16 (what training computed in),
                     the per-layer scalars in float32
  tokenizer.json     the same BPE as nanochat's tiktoken encoding, as a Hugging Face tokenizer
  reference.json     a few logits from the PyTorch model, used by the parity test

The tokenizer is checked against tiktoken on real text before anything is written.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import pickle
import struct
import sys

import torch

SPECIAL_TOKENS = ["<|bos|>", "<|user_start|>", "<|user_end|>", "<|assistant_start|>", "<|assistant_end|>",
                  "<|python_start|>", "<|python_end|>", "<|output_start|>", "<|output_end|>"]
# nanochat's chat format (tokenizer.render_conversation): <|bos|>, then user turns in
# <|user_start|>..<|user_end|> and assistant turns in <|assistant_start|>..<|assistant_end|>.
# A system message has no slot of its own: it is prepended to the first user message.
CHAT_TEMPLATE = (
    "{{ '<|bos|>' }}{% set ns = namespace(sys='') %}"
    "{% for m in messages %}"
    "{% if m['role'] == 'system' %}{% set ns.sys = ns.sys + m['content'] + '\\n\\n' %}"
    "{% elif m['role'] == 'assistant' %}{{ '<|assistant_start|>' + m['content'] + '<|assistant_end|>' }}"
    "{% else %}{{ '<|user_start|>' + ns.sys + m['content'] + '<|user_end|>' }}{% set ns.sys = '' %}"
    "{% endif %}{% endfor %}"
    "{% if add_generation_prompt %}{{ '<|assistant_start|>' }}{% endif %}"
)
REFERENCE_TEXTS = [
    "The capital of France is Paris. The capital of Germany is",
    "def fibonacci(n):\n    if n < 2:\n        return n\n    return",
    "In 1969, Neil Armstrong became the first person to walk on the",
]


# ----------------------------------------------------------------------------- weights

def save_safetensors(path: str, tensors: dict[str, torch.Tensor]):
    """Minimal safetensors writer (header length, JSON header, raw little-endian bytes)."""
    names = {torch.bfloat16: "BF16", torch.float32: "F32", torch.float16: "F16"}
    header, blobs, off = {}, [], 0
    for k, t in tensors.items():
        t = t.contiguous().cpu()
        raw = (t.view(torch.int16) if t.dtype == torch.bfloat16 else t).numpy().tobytes()
        header[k] = {"dtype": names[t.dtype], "shape": list(t.shape), "data_offsets": [off, off + len(raw)]}
        blobs.append(raw)
        off += len(raw)
    header["__metadata__"] = {"format": "mlx"}
    h = json.dumps(header, separators=(",", ":")).encode()
    h += b" " * (-len(h) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)))
        f.write(h)
        for b in blobs:
            f.write(b)


def convert_weights(sd: dict) -> dict:
    out = {}
    for k, v in sd.items():
        k = k.removeprefix("_orig_mod.")
        out[k] = v.float() if v.ndim <= 1 else v.to(torch.bfloat16)   # scalars stay fp32
    return out


# ----------------------------------------------------------------------------- tokenizer

def _bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


def _split_in_two(token: bytes, ranks: dict, max_rank: int):
    """Replay BPE on `token` using only merges ranked below it: tiktoken always ends with
    exactly two parts, and that pair is the merge that creates `token`."""
    parts = [bytes([b]) for b in token]
    while True:
        best, idx = None, None
        for i in range(len(parts) - 1):
            r = ranks.get(parts[i] + parts[i + 1])
            if r is not None and r < max_rank and (best is None or r < best):
                best, idx = r, i
        if best is None:
            break
        parts = parts[:idx] + [parts[idx] + parts[idx + 1]] + parts[idx + 2:]
    return parts


def build_tokenizer_json(enc) -> dict:
    ranks = enc._mergeable_ranks
    b2u = _bytes_to_unicode()
    show = lambda b: "".join(b2u[x] for x in b)
    vocab = {show(tok): r for tok, r in ranks.items()}
    merges = []
    for tok, r in sorted(ranks.items(), key=lambda kv: kv[1]):
        if len(tok) == 1:
            continue
        parts = _split_in_two(tok, ranks, r)
        assert len(parts) == 2, (tok, parts)
        merges.append([show(parts[0]), show(parts[1])])
    added = [{"id": i, "content": s, "single_word": False, "lstrip": False, "rstrip": False,
              "normalized": False, "special": True} for s, i in sorted(enc._special_tokens.items(), key=lambda x: x[1])]
    return {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": added,
        "normalizer": None,
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            {"type": "Split", "pattern": {"Regex": enc._pat_str}, "behavior": "Isolated", "invert": False},
            {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": False},
        ]},
        "post_processor": None,
        "decoder": {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": True, "use_regex": True},
        "model": {"type": "BPE", "dropout": None, "unk_token": None, "continuing_subword_prefix": None,
                  "end_of_word_suffix": None, "fuse_unk": False, "byte_fallback": False,
                  "ignore_merges": True, "vocab": vocab, "merges": merges},
    }


def check_tokenizer(tok_json: dict, enc, texts: list[str]):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_str(json.dumps(tok_json))
    bad = 0
    for t in texts:
        a = enc.encode_ordinary(t)
        b = tok.encode(t, add_special_tokens=False).ids
        if a != b:
            bad += 1
            if bad <= 3:
                print(f"  tokenizer mismatch on {t[:80]!r}: tiktoken {a[:20]} vs HF {b[:20]}", file=sys.stderr)
        elif tok.decode(b, skip_special_tokens=False) != t:
            bad += 1
            print(f"  decode mismatch on {t[:80]!r}", file=sys.stderr)
    s = "<|bos|>Hello<|user_start|>hi<|user_end|>"
    assert tok.encode(s, add_special_tokens=False).ids == enc.encode(s, allowed_special="all")
    if bad:
        raise SystemExit(f"tokenizer conversion differs from tiktoken on {bad}/{len(texts)} texts")
    print(f"  tokenizer: identical to tiktoken on {len(texts)} texts", flush=True)


def sample_texts(n=400) -> list[str]:
    texts = ["Hello world!", "  leading spaces\n\n\ttabs", "Numbers 1234567 and 3.14159", "emoji 😀👍🏽 ünïcödé 日本語",
             "CamelCaseWord snake_case_word don't we'll I'M", "def f(x):\n    return x**2  # comment\n"]
    shards = sorted(glob.glob(os.path.expanduser("~/.cache/nanochat/base_data*/shard_*.parquet")))
    if shards:
        import pyarrow.parquet as pq
        t = pq.read_table(shards[-1], columns=["text"]).slice(0, n)["text"].to_pylist()
        texts += [x[:4000] for x in t]
    return texts


# ----------------------------------------------------------------------------- reference

def reference_logits(ckpt_dir: str, step: int, enc) -> dict:
    """Run the original PyTorch model (fp32, CPU) on a few texts and keep what the
    parity test needs: the top-5 next tokens at each position and the mean loss."""
    sys.path.insert(0, os.path.expanduser("~/SoftEngineering/nanochat"))
    from nanochat.checkpoint_manager import build_model
    model, _, _ = build_model(ckpt_dir, step, torch.device("cpu"), "eval")
    bos = enc.encode_single_token("<|bos|>")
    out = []
    with torch.no_grad():
        for t in REFERENCE_TEXTS:
            ids = [bos] + enc.encode_ordinary(t)
            logits = model(torch.tensor([ids]))[0].float()
            lp = torch.log_softmax(logits, -1)
            nll = -lp[:-1].gather(1, torch.tensor(ids[1:])[:, None])[:, 0]
            top = lp.topk(5, -1)
            out.append({"ids": ids, "loss": nll.mean().item(), "top_ids": top.indices.tolist(),
                        "top_lp": top.values.tolist()})
    return {"dtype": "float32 (CPU)", "texts": out}


# ----------------------------------------------------------------------------- main

def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("checkpoint_dir", help="e.g. ~/.cache/nanochat/base_checkpoints/d12")
    p.add_argument("--out", default="~/models")
    p.add_argument("--tokenizer", default="~/.cache/nanochat/tokenizer/tokenizer.pkl")
    p.add_argument("--steps", type=int, nargs="*", help="default: every step in the folder")
    p.add_argument("--name", help="folder prefix (default nanochat-<tag>)")
    p.add_argument("--no-reference", action="store_true")
    a = p.parse_args()
    ckpt = os.path.expanduser(a.checkpoint_dir)
    tag = os.path.basename(ckpt.rstrip("/"))
    # base_checkpoints/<tag> -> pretrained; chatsft_checkpoints/<tag> -> SFT (chat format)
    phase = {"chatsft_checkpoints": "sft", "chatrl_checkpoints": "rl"}.get(
        os.path.basename(os.path.dirname(ckpt.rstrip("/"))), "base")
    out_root = os.path.expanduser(a.out)
    with open(os.path.expanduser(a.tokenizer), "rb") as f:
        enc = pickle.load(f)

    print("[convert] tokenizer", flush=True)
    tok_json = build_tokenizer_json(enc)
    check_tokenizer(tok_json, enc, sample_texts())
    bos = enc.encode_single_token("<|bos|>")
    tok_config = {"tokenizer_class": "PreTrainedTokenizerFast", "bos_token": "<|bos|>", "eos_token": "<|bos|>",
                  "add_bos_token": False, "add_eos_token": False, "clean_up_tokenization_spaces": False,
                  "model_max_length": 2048}

    steps = a.steps or sorted(int(os.path.basename(m)[6:12]) for m in glob.glob(os.path.join(ckpt, "model_*.pt")))
    for step in steps:
        with open(os.path.join(ckpt, f"meta_{step:06d}.json")) as f:
            meta = json.load(f)
        mc = meta["model_config"]
        prefix = a.name or f"nanochat-{tag}" + ("" if phase == "base" else f"-{phase}")
        dest = os.path.join(out_root, f"{prefix}-step{step:06d}")
        os.makedirs(dest, exist_ok=True)
        print(f"[convert] step {step} -> {dest}", flush=True)
        sd = torch.load(os.path.join(ckpt, f"model_{step:06d}.pt"), map_location="cpu", weights_only=True)
        w = convert_weights(sd)
        padded = w["transformer.wte.weight"].shape[0]
        head_dim = mc["n_embd"] // mc["n_head"]
        config = {
            "model_type": "nanochat", **mc, "padded_vocab_size": padded,
            # Hugging Face names, read by smol-lab's architecture panel
            "num_hidden_layers": mc["n_layer"], "num_attention_heads": mc["n_head"],
            "num_key_value_heads": mc["n_kv_head"], "hidden_size": mc["n_embd"], "head_dim": head_dim,
            "intermediate_size": 4 * mc["n_embd"], "max_position_embeddings": mc["sequence_len"],
            "tie_word_embeddings": False, "bos_token_id": bos,
            # a chat model ends its turn with <|assistant_end|>; a base model "ends" by starting a new document
            "eos_token_id": bos if phase == "base" else [enc.encode_single_token("<|assistant_end|>"), bos],
            "rope_theta": 100000.0,
            "nanochat": {"phase": phase, "checkpoint": os.path.join(ckpt, f"model_{step:06d}.pt"), "step": step,
                         "val_bpb": meta.get("val_bpb"), "total_batch_size": meta.get("total_batch_size"),
                         "tokens_seen": step * meta["total_batch_size"] if meta.get("total_batch_size") and phase == "base" else None,
                         "train_config": meta.get("user_config")},
        }
        save_safetensors(os.path.join(dest, "model.safetensors"), w)
        with open(os.path.join(dest, "config.json"), "w") as f:
            json.dump(config, f, indent=2)
        with open(os.path.join(dest, "tokenizer.json"), "w") as f:
            json.dump(tok_json, f, ensure_ascii=False)
        with open(os.path.join(dest, "tokenizer_config.json"), "w") as f:
            json.dump({**tok_config, "chat_template": CHAT_TEMPLATE} if phase != "base" else tok_config, f, indent=2)
        if not a.no_reference:
            with open(os.path.join(dest, "reference.json"), "w") as f:
                json.dump(reference_logits(ckpt, step, enc), f)
    print("[convert] done", flush=True)


if __name__ == "__main__":
    main()

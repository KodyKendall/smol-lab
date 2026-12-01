"""Download intermediate SmolLM3 training checkpoints and convert them to 8-bit MLX.

Hugging Face publishes them as full-precision transformers weights (~6.2 GB each) in
HuggingFaceTB/SmolLM3-3B-checkpoints, one git branch per checkpoint. We download one,
quantize it to 8-bit (~3.3 GB, same as the other smol-lab models) and delete the original,
so peak extra disk use is ~9.5 GB and only the 8-bit copy is kept.

    uv run smol-lab-fetch sft apo          # by model id or short name
    uv run smol-lab-fetch --list
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys

from . import models as M

CHECKPOINT_REPO = "HuggingFaceTB/SmolLM3-3B-checkpoints"
MODELS_DIR = M.MODELS_DIR
NEED_FREE_GB = 10.0


def local_dir(model_id: str) -> str:
    return os.path.join(MODELS_DIR, model_id)


def fetchable() -> dict[str, M.ModelSpec]:
    return {m.id: m for m in M.MODELS.values() if m.revision}


def _free_gb(path: str) -> float:
    os.makedirs(path, exist_ok=True)
    return shutil.disk_usage(path).free / 1e9


def fetch(spec: M.ModelSpec, bits: int = 8, log=print) -> str:
    from huggingface_hub import snapshot_download
    from mlx_lm.convert import convert

    out = spec.repo
    if M.is_downloaded(out):
        log(f"{spec.id}: already at {out}")
        return out
    free = _free_gb(MODELS_DIR)
    if free < NEED_FREE_GB:
        raise SystemExit(f"{spec.id}: need ~{NEED_FREE_GB:.0f} GB free to download and convert, "
                         f"only {free:.1f} GB available")
    tmp = out + ".download"
    try:
        log(f"{spec.id}: downloading {CHECKPOINT_REPO}@{spec.revision} (~6.2 GB)...")
        snapshot_download(CHECKPOINT_REPO, revision=spec.revision, local_dir=tmp)
        log(f"{spec.id}: converting to {bits}-bit MLX...")
        if os.path.exists(out):
            shutil.rmtree(out)
        convert(hf_path=tmp, mlx_path=out, quantize=True, q_bits=bits, q_group_size=64)
        for extra in ("chat_template.jinja",):     # keep the checkpoint's own chat template
            src = os.path.join(tmp, extra)
            if os.path.exists(src) and not os.path.exists(os.path.join(out, extra)):
                shutil.copy(src, out)
    except BaseException:
        shutil.rmtree(out, ignore_errors=True)
        raise
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    log(f"{spec.id}: done -> {out}")
    return out


def _resolve(name: str) -> M.ModelSpec:
    table = fetchable()
    for key in (name, f"smollm3-{name}"):
        if key in table:
            return table[key]
    raise SystemExit(f"unknown checkpoint {name!r}; choose from: {', '.join(table)}")


def main():
    p = argparse.ArgumentParser(description="Download SmolLM3 training-stage checkpoints for smol-lab")
    p.add_argument("names", nargs="*", help="model ids or short names (sft, apo, midtrain)")
    p.add_argument("--list", action="store_true")
    p.add_argument("--bits", type=int, default=8, choices=(4, 8))
    a = p.parse_args()
    if a.list or not a.names:
        for m in fetchable().values():
            state = "downloaded" if M.is_downloaded(m.repo) else "not downloaded"
            print(f"{m.id:18} {m.revision:18} {state}")
        print(f"\nfree disk: {_free_gb(MODELS_DIR):.1f} GB (each needs ~{NEED_FREE_GB:.0f} GB "
              f"during download, ~3.3 GB after)")
        return
    for name in a.names:
        fetch(_resolve(name), bits=a.bits, log=lambda s: print(f"[smol-lab-fetch] {s}", flush=True))


if __name__ == "__main__":
    sys.exit(main())

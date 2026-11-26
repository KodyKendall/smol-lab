"""Model registry: which weights each public model id maps to, plus loading."""
from __future__ import annotations

import os
import threading
from dataclasses import dataclass, field

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


@dataclass(frozen=True)
class ModelSpec:
    id: str                    # public id used in the API ("model": "...")
    repo: str                  # Hugging Face repo with MLX weights
    stage: str                 # where it sits in the training pipeline
    description: str
    chat_template: bool        # does the tokenizer ship a chat template?
    defaults: dict = field(default_factory=dict)   # default sampling params
    think: bool = False        # virtual variant: reasoning on by default
    weights_of: str | None = None   # share loaded weights with another id


MODELS: dict[str, ModelSpec] = {m.id: m for m in [
    ModelSpec(
        id="smollm3",
        repo="mlx-community/SmolLM3-3B-8bit",
        stage="post-trained",
        description="SmolLM3-3B after mid-training, SFT, APO and model merging. "
                    "Chat model; reasoning off by default.",
        chat_template=True,
        defaults={"temperature": 0.6, "top_p": 0.95},
    ),
    ModelSpec(
        id="smollm3-think",
        repo="mlx-community/SmolLM3-3B-8bit",
        stage="post-trained",
        description="Same weights as smollm3, with reasoning (<think>) turned on.",
        chat_template=True,
        defaults={"temperature": 0.6, "top_p": 0.95},
        think=True,
        weights_of="smollm3",
    ),
    ModelSpec(
        id="smollm3-base",
        repo="mlx-community/SmolLM3-3B-Base-8bit",
        stage="pretrained",
        description="SmolLM3-3B-Base: pretraining only. It continues text; it was never "
                    "taught to chat. Chat requests use a plain 'User:/Assistant:' transcript.",
        chat_template=False,
        defaults={"temperature": 0.7, "top_p": 0.9},
    ),
]}


def resolve_repo(repo: str) -> str:
    """Local path for a repo: use the HF cache when possible (no network)."""
    if os.path.isdir(repo):
        return repo
    from huggingface_hub import snapshot_download
    try:
        return snapshot_download(repo, local_files_only=True)
    except Exception:
        print(f"[smol-lab] downloading {repo} (first run only, ~3 GB)...", flush=True)
        return snapshot_download(repo)


def is_downloaded(repo: str) -> bool:
    from huggingface_hub import snapshot_download
    try:
        snapshot_download(repo, local_files_only=True)
        return True
    except Exception:
        return False


class Registry:
    """Lazily loads engines. Variants that share weights share one engine."""

    def __init__(self, engine_factory=None):
        self._engines = {}
        self._lock = threading.Lock()
        self._factory = engine_factory

    def spec(self, model_id: str) -> ModelSpec:
        if model_id not in MODELS:
            raise KeyError(model_id)
        return MODELS[model_id]

    def engine(self, model_id: str):
        spec = self.spec(model_id)
        key = spec.weights_of or spec.id
        with self._lock:
            if key not in self._engines:
                factory = self._factory
                if factory is None:
                    from .engine import MLXEngine
                    factory = MLXEngine
                self._engines[key] = factory(MODELS[key])
            return self._engines[key]

    def loaded(self) -> list[str]:
        return list(self._engines)

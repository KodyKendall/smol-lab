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
    revision: str | None = None     # branch of SmolLM3-3B-checkpoints (fetched by smol-lab-fetch)
    random_init: bool = False       # no training at all: random weights, built at load time
    label: str = ""                 # short name for the model picker
    family: str = "smollm3"         # chat dialect + architecture family (see chat_format.DIALECTS)
    bos: str = ""                   # token text put in front of every prompt (nanochat: "<|bos|>")


MODELS_DIR = os.path.join(os.path.expanduser("~"), ".smol-lab", "models")
BASE_REPO = "mlx-community/SmolLM3-3B-Base-8bit"
# Nemotron has no 8-bit MLX build on the Hub; convert it once with
#   mlx_lm.convert --hf-path nvidia/NVIDIA-Nemotron-Nano-9B-v2[-Base] -q --q-bits 8
# and put the folders here (or point SMOL_LAB_NEMOTRON_DIR elsewhere).
NEMOTRON_DIR = os.path.expanduser(os.environ.get("SMOL_LAB_NEMOTRON_DIR", "~/models"))
NEMOTRON_CONVERT = ("convert it with `mlx_lm.convert --hf-path nvidia/{name} -q --q-bits 8 "
                    "--mlx-path {path}`")
FAMILY_NAMES = {"smollm3": "SmolLM3-3B", "nemotron": "Nemotron Nano 9B v2"}
# Your own nanochat runs, converted with tools/convert_nanochat.py into
# <dir>/nanochat-<tag>-step<NNNNNN>/ folders. Every folder found becomes a model.
NANOCHAT_DIR = os.path.expanduser(os.environ.get("SMOL_LAB_NANOCHAT_DIR", "~/models"))


MODELS: dict[str, ModelSpec] = {m.id: m for m in [
    # Listed in training order: this is the order of the model picker.
    ModelSpec(
        id="smollm3-random",
        repo=BASE_REPO,             # only its config and tokenizer are used
        stage="0 · random init",
        label="Random init (no training)",
        description="SmolLM3's exact architecture and tokenizer with random weights (normal, "
                    "std 0.02): what the model is before it has seen a single token. Built locally "
                    "at load time with a fixed seed; nothing to download.",
        chat_template=False,
        defaults={"temperature": 1.0, "top_p": 1.0},
        random_init=True,
    ),
    ModelSpec(
        id="smollm3-base",
        repo=BASE_REPO,
        stage="1 · pretrained",
        label="Base (after pretraining)",
        description="SmolLM3-3B-Base: pretraining only (11.2T tokens + long-context extension). It "
                    "continues text; it was never taught to chat. Chat requests use a plain "
                    "'User:/Assistant:' transcript.",
        chat_template=False,
        defaults={"temperature": 0.7, "top_p": 0.9},
    ),
    ModelSpec(
        id="smollm3-midtrain",
        repo=os.path.join(MODELS_DIR, "smollm3-midtrain"),
        stage="2 · mid-trained",
        label="Mid-training (reasoning)",
        description="Checkpoint it-mid-training: Base after mid-training on ~140B tokens of "
                    "reasoning traces, before SFT. Download with `uv run smol-lab-fetch midtrain`.",
        chat_template=True,
        defaults={"temperature": 0.6, "top_p": 0.95},
        revision="it-mid-training",
    ),
    ModelSpec(
        id="smollm3-sft",
        repo=os.path.join(MODELS_DIR, "smollm3-sft"),
        stage="3 · SFT",
        label="SFT (supervised fine-tuning)",
        description="Checkpoint it-SFT: after supervised fine-tuning on chat, reasoning and "
                    "tool-calling data (smoltalk2 SFT), before preference tuning. Download with "
                    "`uv run smol-lab-fetch sft`.",
        chat_template=True,
        defaults={"temperature": 0.6, "top_p": 0.95},
        revision="it-SFT",
    ),
    ModelSpec(
        id="smollm3-apo",
        repo=os.path.join(MODELS_DIR, "smollm3-apo"),
        stage="4 · APO",
        label="APO (preference-tuned)",
        description="Checkpoint it-soup-APO: SFT model after Anchored Preference Optimization "
                    "(a DPO variant), several runs averaged into a 'soup'. Before the final merge. "
                    "Download with `uv run smol-lab-fetch apo`.",
        chat_template=True,
        defaults={"temperature": 0.6, "top_p": 0.95},
        revision="it-soup-APO",
    ),
    ModelSpec(
        id="smollm3",
        repo="mlx-community/SmolLM3-3B-8bit",
        stage="5 · final",
        label="Final (released SmolLM3-3B)",
        description="The released SmolLM3-3B: mid-training, SFT, APO and model merging. "
                    "Chat model; reasoning off by default.",
        chat_template=True,
        defaults={"temperature": 0.6, "top_p": 0.95},
    ),
    ModelSpec(
        id="smollm3-think",
        repo="mlx-community/SmolLM3-3B-8bit",
        stage="5 · final",
        label="Final, reasoning on",
        description="Same weights as smollm3, with reasoning (<think>) turned on.",
        chat_template=True,
        defaults={"temperature": 0.6, "top_p": 0.95},
        think=True,
        weights_of="smollm3",
    ),
    # ---- NVIDIA Nemotron Nano 9B v2: a hybrid Mamba-2 / attention model, also fully open
    # (pretraining data, post-training data, recipe). Only two public stages.
    ModelSpec(
        id="nemotron-base",
        repo=os.path.join(NEMOTRON_DIR, "NVIDIA-Nemotron-Nano-9B-v2-Base-8bit"),
        stage="1 · pretrained",
        label="Base (after pretraining)",
        description="NVIDIA-Nemotron-Nano-9B-v2-Base: pretraining only (Nemotron Pretraining "
                    "Dataset v1), then pruned and distilled from a 12B base. 56 layers: 27 Mamba-2, 4 "
                    "attention, 25 MLP. It continues text; chat requests use a plain transcript.",
        chat_template=False,
        defaults={"temperature": 0.7, "top_p": 0.9},
        family="nemotron",
    ),
    ModelSpec(
        id="nemotron",
        repo=os.path.join(NEMOTRON_DIR, "NVIDIA-Nemotron-Nano-9B-v2-8bit"),
        stage="2 · post-trained",
        label="Post-trained (SFT + RL)",
        description="NVIDIA-Nemotron-Nano-9B-v2: the base after supervised fine-tuning and "
                    "reinforcement learning (NeMo-RL) on the open Nemotron Post-Training datasets. "
                    "Reasoning off here (\"/no_think\"); see nemotron-think.",
        chat_template=True,
        defaults={"temperature": 0.6, "top_p": 0.95},
        family="nemotron",
    ),
    ModelSpec(
        id="nemotron-think",
        repo=os.path.join(NEMOTRON_DIR, "NVIDIA-Nemotron-Nano-9B-v2-8bit"),
        stage="2 · post-trained",
        label="Post-trained, reasoning on",
        description="Same weights as nemotron, with reasoning on (\"/think\", the model's own "
                    "default). Its reply starts inside an open <think> block.",
        chat_template=True,
        defaults={"temperature": 0.6, "top_p": 0.95},
        think=True,
        weights_of="nemotron",
        family="nemotron",
    ),
]}


def _nanochat_specs(root: str = NANOCHAT_DIR) -> list[ModelSpec]:
    """One model per converted nanochat checkpoint, grouped into a family per run (tag)."""
    import glob
    import json
    import re
    runs: dict[str, list] = {}
    for path in glob.glob(os.path.join(root, "nanochat-*-step*")):
        m = re.fullmatch(r"(nanochat-.+?)(-sft|-rl)?-step(\d+)", os.path.basename(path))
        if not m or not os.path.exists(os.path.join(path, "config.json")):
            continue
        try:
            with open(os.path.join(path, "config.json")) as f:
                cfg = json.load(f)
        except Exception:
            continue
        if cfg.get("model_type") != "nanochat":
            continue
        runs.setdefault(m.group(1), []).append(((m.group(2) or "")[1:], int(m.group(3)), path, cfg))
    specs, specs_post = [], []
    for run, all_ckpts in sorted(runs.items()):
        FAMILY_NAMES[run] = f"{run} (yours)"
        for phase in ("sft", "rl"):
            done = sorted(c for c in all_ckpts if c[0] == phase)
            for (_, step, path, cfg) in done:
                final = step == done[-1][1]
                name = {"sft": "SFT", "rl": "RL"}[phase]
                if phase == "sft":
                    label = f"SFT (supervised fine-tuning, step {step:,})"
                    desc = (f"Your nanochat model after supervised fine-tuning (step {step:,}): the pretrained "
                            "base trained further on conversations in nanochat's chat format "
                            "(<|user_start|>…<|user_end|><|assistant_start|>…<|assistant_end|>). ")
                else:
                    label = f"RL (math reinforcement learning, step {step:,})"
                    desc = (f"Your nanochat model after reinforcement learning (step {step:,}): the SFT model "
                            "trained on GSM8K grade-school math with nanochat's simplified GRPO (close to "
                            "REINFORCE). It samples answers, and the ones with the right final number are "
                            "rewarded. Expect better arithmetic word problems, and possibly worse everything else. ")
                desc += ("No reasoning mode. Its calculator works like in nanochat: when it writes "
                         "<|python_start|>48/2<|python_end|>, smol-lab evaluates the expression and inserts "
                         "<|output_start|>24.0<|output_end|> for it to continue from.")
                specs_post.append(ModelSpec(
                    id=f"{run}-{phase}" if final else f"{run}-{phase}-step{step}",
                    repo=path,
                    stage=f"{2 if phase == 'sft' else 3} · {name}",
                    label=label,
                    description=desc,
                    chat_template=True,
                    defaults={"temperature": 0.6, "top_p": 0.95},
                    family=run,
                    bos="<|bos|>",
                ))
        ckpts = sorted((c[1], c[2], c[3]) for c in all_ckpts if c[0] == "")
        if not ckpts:
            continue
        last = ckpts[-1][0]
        for n, (step, path, cfg) in enumerate(ckpts):
            info = cfg.get("nanochat") or {}
            toks, bpb = info.get("tokens_seen"), info.get("val_bpb")
            pct = round(100 * step / last)
            facts = [f"step {step:,}"]
            if toks:
                facts.append(f"{toks / 1e9:.2f}B tokens seen" if toks >= 1e9 else f"{toks / 1e6:.0f}M tokens seen")
            if bpb:
                facts.append(f"val bpb {bpb:.3f}")
            if step == 0:
                stage, label = "0 · random init", "Random init (step 0, no training)"
                where = "before any training (step 0: nanochat's own random initialization, seeded)"
            else:
                stage = f"1 · pretraining {pct}%"
                label = f"Pretraining {pct}% (step {step:,})" if step != last else f"Pretrained, final (step {step:,})"
                where = f"checkpoint at {pct}% of pretraining"
            specs.append(ModelSpec(
                id=run if step == last else f"{run}-step{step}",
                repo=path,
                stage=stage,
                label=label,
                description=(f"Your nanochat model ({cfg.get('n_layer')} layers, {cfg.get('n_embd')} wide), "
                             f"{where}: " + ", ".join(facts) + ". Trained from "
                             "scratch with github.com/karpathy/nanochat on the DGX Spark. A base model: it "
                             "continues text, so chat requests use a plain 'User:/Assistant:' transcript. Every "
                             "prompt starts with <|bos|>, as every training document did."),
                chat_template=False,
                defaults={"temperature": 0.7, "top_p": 0.9},
                family=run,
                bos="<|bos|>",
            ))
        specs += [p for p in specs_post if p.family == run]
    return specs


MODELS.update({m.id: m for m in _nanochat_specs()})


def resolve_repo(repo: str) -> str:
    """Local path for a repo: use the HF cache when possible (no network)."""
    if os.path.isdir(repo):
        return repo
    if repo.startswith(MODELS_DIR):
        name = os.path.basename(repo).removeprefix("smollm3-")
        raise FileNotFoundError(f"checkpoint not downloaded yet: run `uv run smol-lab-fetch {name}`")
    if repo.startswith(NEMOTRON_DIR):
        name = os.path.basename(repo).removesuffix("-8bit")
        raise FileNotFoundError("Nemotron weights not found: " + NEMOTRON_CONVERT.format(name=name, path=repo))
    from huggingface_hub import snapshot_download
    try:
        return snapshot_download(repo, local_files_only=True)
    except Exception:
        print(f"[smol-lab] downloading {repo} (first run only, ~3 GB)...", flush=True)
        return snapshot_download(repo)


def is_downloaded(repo: str) -> bool:
    if os.path.isabs(repo):
        return os.path.exists(os.path.join(repo, "config.json"))
    from huggingface_hub import snapshot_download
    try:
        snapshot_download(repo, local_files_only=True)
        return True
    except Exception:
        return False


def weights_gb(repo: str) -> float:
    """Size of the weight files on disk, a good estimate of their memory footprint."""
    try:
        path = repo if os.path.isdir(repo) else resolve_repo(repo)
        return sum(os.path.getsize(os.path.join(path, f)) for f in os.listdir(path)
                   if f.endswith(".safetensors")) / 1e9
    except Exception:
        return 0.0


class Registry:
    """Lazily loads engines. Variants that share weights share one engine.

    Loaded models stay in memory until loading another would go over `max_gb`
    (default 22 GB, env SMOL_LAB_MAX_GB); then the least recently used ones are
    unloaded. A 9B Nemotron is ~9.4 GB at 8-bit, SmolLM3-3B ~3.3 GB."""

    def __init__(self, engine_factory=None, max_gb: float | None = None):
        self._engines = {}
        self._lock = threading.Lock()
        self._factory = engine_factory
        self.max_gb = float(max_gb if max_gb is not None else os.environ.get("SMOL_LAB_MAX_GB", 22))
        self._sizes: dict[str, float] = {}
        self._tokenizers: dict[str, object] = {}
        self.evicted: list[str] = []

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
                    need = weights_gb(MODELS[key].repo)
                    self._make_room(need)
                    self._sizes[key] = need
                self._engines[key] = factory(MODELS[key])
            else:
                self._engines[key] = self._engines.pop(key)     # mark most recently used
            return self._engines[key]

    def _make_room(self, need: float):
        while self._engines and sum(self._sizes.get(k, 0) for k in self._engines) + need > self.max_gb:
            old = next(iter(self._engines))                      # least recently used
            del self._engines[old]
            self._sizes.pop(old, None)
            self.evicted.append(old)
            print(f"[smol-lab] unloaded {old} to stay under {self.max_gb:g} GB", flush=True)
            import gc
            gc.collect()
            try:
                import mlx.core as mx
                mx.clear_cache()
            except Exception:
                pass

    def tokenizer(self, model_id: str):
        """An object with the tokenizer methods: the loaded engine if there is one,
        otherwise a tokenizer-only stand-in (no weights loaded)."""
        spec = self.spec(model_id)
        key = spec.weights_of or spec.id
        with self._lock:
            if key in self._engines:
                return self._engines[key]
        if self._factory is not None:                # tests: the fake engine is light anyway
            return self.engine(model_id)
        repo = MODELS[key].repo
        if repo not in self._tokenizers:
            from .engine import TokenizerEngine
            self._tokenizers[repo] = TokenizerEngine(MODELS[key])
        return self._tokenizers[repo]

    def available(self, model_id: str) -> bool:
        """Weights are on disk (always true for a test engine factory)."""
        spec = self.spec(model_id)
        return self._factory is not None or is_downloaded(MODELS[spec.weights_of or spec.id].repo)

    def loaded(self) -> list[str]:
        return list(self._engines)

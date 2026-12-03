# smol-lab 🔬

**See how a language model actually works.** smol-lab runs [SmolLM3-3B](https://huggingface.co/HuggingFaceTB/SmolLM3-3B)
locally behind an **OpenAI-compatible API**, logs every request, and comes with a small web lab for inspecting the
parts a normal chat app hides: tokens, the chat template, the context window, per-token probabilities, the KV cache,
reasoning, and tool calls.

SmolLM3 is a good model to learn from because Hugging Face published *everything*: the pretrained base model, the
post-trained chat model, the training data, and the recipe. smol-lab serves both, so you can compare a model before
and after post-training on the same prompt.

![Chat with a live context-window bar](docs/images/chat.png)

## Two model families

| Family | Models | Architecture |
|---|---|---|
| **SmolLM3-3B** (Hugging Face) | random init, base, mid-trained, SFT, APO, final | 36 transformer layers (attention + MLP) |
| **Nemotron Nano 9B v2** (NVIDIA) | `nemotron-base`, `nemotron`, `nemotron-think` | 56 hybrid layers: 27 Mamba-2, 4 attention, 25 MLP |

Nemotron has no 8-bit MLX build on the Hub; convert it once (~18 GB download each, 9.4 GB result):

```bash
uvx --from mlx-lm mlx_lm.convert --hf-path nvidia/NVIDIA-Nemotron-Nano-9B-v2 -q --q-bits 8 --mlx-path ~/models/NVIDIA-Nemotron-Nano-9B-v2-8bit
uvx --from mlx-lm mlx_lm.convert --hf-path nvidia/NVIDIA-Nemotron-Nano-9B-v2-Base -q --q-bits 8 --mlx-path ~/models/NVIDIA-Nemotron-Nano-9B-v2-Base-8bit
```

(`SMOL_LAB_NEMOTRON_DIR` points elsewhere.) Loaded models stay in memory until the next one would exceed
`SMOL_LAB_MAX_GB` (default 22); then the least recently used is unloaded. Mamba layers keep a running state
that can't be rewound, so for Nemotron the server snapshots the cache just before each reply; the next chat
turn restores it instead of re-reading the conversation.

## Quick start

Requirements: an Apple Silicon Mac, [uv](https://docs.astral.sh/uv/), and ~7 GB of disk for the two models.

```bash
git clone https://github.com/<you>/smol-lab.git
cd smol-lab
uv run smol-lab
```

Open the printed URL (default **http://127.0.0.1:8765**, or the next free port). The first run downloads the
8-bit MLX weights from Hugging Face (~3.3 GB per model).

```text
uv run smol-lab --preload smollm3,smollm3-base   # load both models at startup
uv run smol-lab --host 0.0.0.0 --port 8765       # reachable from Docker / other machines
```

## What's in the lab

| Page | What you learn |
|---|---|
| **Chat** | Talk to the model while a live bar shows how your context window is spent: system prompt, tool definitions, each message, the generation prompt, and the space reserved for the reply. Shrink the window and watch old messages get dropped. Turn on tools and watch the full loop: the model writes a tool call, the client runs it, the result goes back in. |
| **Inspector** (click *Inspect →* on any reply) | The exact string the model saw (special tokens highlighted) and the same thing as tokens. Every generated token colored by its probability; click one to see the alternatives the model considered. Timing (time to first token, prompt processing vs generation speed), prefix-cache hits, KV-cache size, peak memory, and the raw request. |
| **Next token** | The one thing an LLM does: a probability for each of 128,256 possible next tokens. Click to append, sample, or go greedy. Drag temperature and watch the distribution sharpen or flatten (computed exactly over the whole vocabulary). |
| **Training stages** | The same prompt to the model at different points in its life: random init → pretrained → mid-trained → SFT → APO → released. Models without a chat template get raw text and continue it; the rest get a chat message. |
| **Tokenizer** | How text becomes ids, for each model family side by side. *Step by step* replays byte-level BPE on your text: special tokens, the pre-tokenizer regex, then every merge in rank order, checked against the real tokenizer. *Vocabulary* maps ids ↔ tokens, with raw bytes and merge ranks. |
| **Embeddings** | The real rows of the embedding matrix: each token's vector as a strip of colors, nearest neighbors over the whole vocabulary, vector arithmetic (king − man + woman), and a 2D PCA map of any word list with exact cosine similarities. |
| **Inside the model** | One forward pass, layer by layer: the pipeline with real shapes, the *logit lens* (what the model would predict after each layer, and when the final answer appears), attention heatmaps for every head of every attention layer, and the logit lens at every position. |
| **Runs** | Every request to the server, from the lab or from any other client, stored in SQLite. |

![Inspector: every token with its probability and alternatives](docs/images/inspector.png)

## Learn with the Claude Code tutor

The repo ships a [Claude Code](https://claude.com/claude-code) skill, `.claude/skills/smol-lab-tutor`, that turns
Claude into a hands-on tutor for how LLMs are trained and how they work. It starts the server, runs live
experiments against SmolLM3, explains the real numbers, and keeps track of your progress across sessions in
`~/.smol-lab/learning-progress.md`. Lessons follow a model's life:

tokens → pretraining (loss & perplexity, measured) → sampling → base vs post-trained → chat templates →
context window & KV cache → reasoning → tool calling → preference optimization (DPO/APO by hand) →
checkpoints and LoRA fine-tuning.

Open Claude Code in this repo and ask something like *"teach me how pretraining works"* or *"next lesson"*.
To use it from any directory: `ln -s "$PWD/.claude/skills/smol-lab-tutor" ~/.claude/skills/smol-lab-tutor`.

The skill's scripts also work on their own:

```bash
bash .claude/skills/smol-lab-tutor/scripts/ensure_server.sh          # start or find the server
python3 .claude/skills/smol-lab-tutor/scripts/lab.py score "The capital of France is Paris."
python3 .claude/skills/smol-lab-tutor/scripts/lab.py next "Once upon a time" --temp 2 --sample
python3 .claude/skills/smol-lab-tutor/scripts/lab.py compare "What is the capital of Utah?"
```

## Use it from any OpenAI client

Base URL `http://127.0.0.1:8765/v1`, any API key.

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8765/v1", api_key="none")
r = client.chat.completions.create(
    model="smollm3",
    messages=[{"role": "user", "content": "What is the capital of Utah?"}],
    logprobs=True, top_logprobs=5,
)
print(r.choices[0].message.content)
print(r.model_extra["smol_lab"]["inspect_url"])   # open this run in the inspector
```

Runs from any client show up in the lab's **Runs** page, so you can chat in a full-featured UI and inspect what happened.

<details>
<summary>LibreChat (running in Docker)</summary>

Start smol-lab with `--host 0.0.0.0`, then add to `librechat.yaml`:

```yaml
endpoints:
  custom:
    - name: "smol-lab"
      apiKey: "none"
      baseURL: "http://host.docker.internal:8765/v1"
      models:
        default: ["smollm3", "smollm3-think", "smollm3-base"]
        fetch: true
      titleConvo: false
```
</details>

### Models

In training order (this is also the order of the model picker):

| id | weights | what it is |
|---|---|---|
| `smollm3-random` | built locally, no download | The architecture before any training: random weights (Normal(0, 0.02)). Perplexity ≈ 250,000, worse than guessing uniformly. |
| `smollm3-base` | `mlx-community/SmolLM3-3B-Base-8bit` | Pretrained only. Default for `/v1/completions`. Chat requests become a plain `User:`/`Assistant:` transcript. |
| `smollm3-midtrain` | checkpoint `it-mid-training` | After mid-training on reasoning traces |
| `smollm3-sft` | checkpoint `it-SFT` | After supervised fine-tuning |
| `smollm3-apo` | checkpoint `it-soup-APO` | After preference optimization (APO), before the final merge |
| `smollm3` | `mlx-community/SmolLM3-3B-8bit` | The released chat model, reasoning off |
| `smollm3-think` | same weights | Reasoning on: `<think>` comes back as `reasoning_content` |

The intermediate checkpoints come from
[`HuggingFaceTB/SmolLM3-3B-checkpoints`](https://huggingface.co/HuggingFaceTB/SmolLM3-3B-checkpoints) and are
downloaded on demand (~6.2 GB each, converted to 8-bit MLX and kept at ~3.3 GB in `~/.smol-lab/models/`):

```bash
uv run smol-lab-fetch --list        # what's downloaded, free disk
uv run smol-lab-fetch sft apo       # or: midtrain
```

### API

| Endpoint | Notes |
|---|---|
| `GET /v1/models` | |
| `POST /v1/chat/completions` | `stream`, `stream_options.include_usage`, `temperature`, `top_p`, `max_tokens` / `max_completion_tokens`, `stop`, `seed`, `logprobs` + `top_logprobs` (≤ 20), `tools`, `tool_choice` (`auto`, `none`, `required`, or a named function) |
| `POST /v1/completions` | Raw text completion. `echo`, legacy `logprobs` (int), `stop`, `stream` |
| `POST /api/render` | The exact prompt, tokens and context breakdown for a request, without generating |
| `POST /api/next_token` | Top-k next-token distribution at any temperature; optionally sample one |
| `POST /api/tokenize` | Tokens with ids and raw bytes |
| `POST /api/score` | How surprised the model is by exact text: per-token log-probabilities, loss, perplexity (≤ 2,048 tokens) |
| `GET /api/runs`, `GET /api/runs/{id}`, `DELETE /api/runs` | The run log |
| `GET /api/tools`, `POST /api/tools/call` | Demo tools: `wikipedia_search` (live; splits comparisons like "X vs Y" into one search per topic) and `wikipedia_view_page` (read a page by section, in parts, or with `find=`), `calculator`, `get_weather` (fake data), and `web_search` + `web_view_page` (Tavily Search and Extract; read a page in parts or with `find=`; only offered when `TAVILY_API_KEY` is set, in the shell or as a `TAVILY_API_KEY=tvly-...` line in `~/.smol-lab/.env`; restart the server after adding it) |

Extra request fields (OpenAI clients pass these via `extra_body`):

| Field | |
|---|---|
| `enable_thinking` | `true` turns on SmolLM3's reasoning (also accepted as `chat_template_kwargs.enable_thinking`) |
| `context_limit` | Pretend the context window is this many tokens |
| `truncation` | Chat: `drop_oldest` (default) or `error`. Completions: `truncate_left` (default) or `error` |

Every response also has a `smol_lab` object (`run_id`, `inspect_url`, `metrics`, `warnings`). OpenAI clients ignore it.

**How tool calling works here:** tool definitions are rendered as text into the system prompt by the chat template.
The model writes `<tool_call>{"name": ..., "arguments": ...}</tool_call>` as ordinary text, and the server parses
that into OpenAI's `tool_calls`. `tool_choice: "required"` is enforced by *prefilling* the start of the reply with
`<tool_call>`, so the model can only continue a call. Tool results are sent back to the model as a user turn wrapped
in `<tool_response>`, which is how SmolLM3 was trained.

## How it's built

```
smol_lab/
  engine.py        MLX inference: token ids in, tokens + logprobs + top-k out, prefix (KV) cache
  worker.py        one thread owns the model; async handlers stream events from it
  generation.py    detokenization, stop strings, cancellation
  chat_format.py   OpenAI messages ↔ SmolLM3 chat template; <think>/<tool_call> parsing
  prepare.py       build the prompt, fit it to the context window, KV-cache math
  openai_api.py    /v1/* endpoints (streaming via Server-Sent Events)
  lab_api.py       /api/* endpoints
  db.py            SQLite run log (~/.smol-lab/runs.sqlite3, override with SMOL_LAB_DB)
  tools.py         demo tools
  checkpoints.py   `smol-lab-fetch`: download + convert official training-stage checkpoints
  cli.py           `smol`: a standalone terminal client (no server needed)
  web/             the lab UI: one HTML page, plain JS, no build step
evals/             tool-calling and hallucination experiments (see docs/findings.md)
tests/             fast tests with a fake engine, plus one real-model smoke test
```

The engine is deliberately small. Reading `engine.py` → `generation.py` → `chat_format.py` is a decent tour of what an
inference server does.

## Terminal client

```bash
uv run smol "Once upon a time"                  # base model continues the text
uv run smol --chat "Explain entropy simply"     # post-trained model answers
uv run smol --compare                           # interactive: every prompt to both models
uv run smol --search                            # chat with a live Wikipedia tool
```

## Development

```bash
uv sync --extra dev
uv run pytest                 # fast tests (no model needed) + real-model test if weights are downloaded
uv run pytest -m "not model"  # fast tests only
```

## Limitations

- **Apple Silicon only for now** (MLX). A CUDA backend (for machines like the NVIDIA DGX Spark) is the obvious next step:
  `engine.py` is the only file that touches MLX.
- **One request at a time.** Requests queue on a single model thread. That's fine for a lab; it's not a production server.
- **No authentication.** It binds to `127.0.0.1` by default. Don't expose it to the internet.

## Ideas / roadmap

- "Watch it learn": also offer pretraining-step checkpoints (one every 94B tokens) and plot loss across them.
- Browse the post-training data ([`smoltalk2`](https://huggingface.co/datasets/HuggingFaceTB/smoltalk2)) rendered
  exactly as the model trained on it.
- LoRA fine-tune the base model yourself with `mlx_lm.lora` and compare.
- Run the evals from the UI.

## Credits

SmolLM3 by [Hugging Face](https://huggingface.co/blog/smollm3) (Apache 2.0). MLX conversions by
[mlx-community](https://huggingface.co/mlx-community). Inference by [MLX](https://github.com/ml-explore/mlx) and
[mlx-lm](https://github.com/ml-explore/mlx-lm). Model weights are downloaded from Hugging Face and are not part of this repo.

## License

[MIT](LICENSE)

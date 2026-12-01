# SmolLM3 facts and measured results

Each fact has a source tag so you can tell the learner how solid it is:
- **[card]** official model card (HuggingFaceTB/SmolLM3-3B and -Base), checked Nov 2026
- **[config]** the model's `config.json` / chat template, read directly
- **[hub]** Hugging Face Hub API listings (repos, branches, dataset sizes), checked Nov 2026
- **[measured]** measured in smol-lab on an Apple-Silicon Mac, 8-bit MLX weights; small samples
- **[general]** standard ML knowledge, not SmolLM3-specific; fine to teach, but say it's general

When a learner asks something not covered here, say what you know from general knowledge and
label it as such. Prefer *measuring* in the lab over recalling numbers.

## Contents
1. Model and architecture
2. Training pipeline
3. Data
4. Checkpoints
5. Tokenizer and chat template
6. Measured behavior

## 1. Model and architecture
- 3B-parameter decoder-only transformer. Apache 2.0. [card]
- 36 layers, hidden size 2048, 16 attention heads, **4 key/value heads** (grouped-query attention,
  GQA: 4 query heads share each K/V head), head dim 128, vocabulary 128,256 tokens. [config]
- **NoPE**: every 4th layer has no rotary position embedding (9 of 36 layers; the card calls it a 3:1 ratio). [config][card]
- Context: trained to 65,536 tokens; the card says up to 128K with YaRN extrapolation (a RoPE scaling trick,
  set via `rope_scaling` in config). [card]
- KV cache per token = 2 (K and V) × 36 layers × 4 KV heads × 128 dims × 2 bytes = **73,728 bytes**
  → ~0.3 GB at 4K tokens, ~4.8 GB at 64K. Without GQA (16 KV heads) it would be 4× larger. [config + arithmetic]
- 6 main languages: English, French, Spanish, German, Italian, Portuguese (some Arabic, Chinese, Russian data too). [card]

## 2. Training pipeline
| Stage | What happened | Source |
|---|---|---|
| Pretraining | **11.2T tokens**, staged curriculum of web, code, math and reasoning data; 384 H100 GPUs; nanotron framework | [card] |
| Long-context extension | 4K → 32K → 64K context (checkpoint branches `lc-4k-to-32k-*`, `lc-32k-to-64k-*`) | [hub] |
| Mid-training | **140B tokens of reasoning** data (teaches step-by-step thinking) | [card] |
| SFT | Supervised fine-tuning on chat-formatted conversations (with and without reasoning traces, tool calls) | [card][hub] |
| Preference alignment | **APO — Anchored Preference Optimization**, a DPO-family method, done with TRL | [card] |
| Merging | Checkpoint branches `it-soup-APO` and `it-LC-expert` indicate a model soup of APO runs merged with a long-context checkpoint; Hugging Face's SmolLM3 blog describes merging to recover long-context ability | [hub] + blog (not re-verified here) |

General background to teach alongside [general]:
- Pretraining objective = next-token prediction; loss = average of −log p(actual next token) (cross-entropy).
  Perplexity = e^loss ("as confused as choosing among N equally likely tokens").
- SFT uses the same loss but only on the assistant's tokens (loss masking). SmolLM3's chat template marks
  assistant content with `{% generation %}` tags, which training libraries use to build that mask. [config]
- DPO-family methods (incl. APO) train on pairs (prompt, chosen, rejected) to raise
  log p(chosen) − log p(rejected) relative to a frozen reference model. "Anchored" variants control how
  the absolute likelihoods move, not just the gap. Keep details at this level unless you've checked the paper.

## 3. Data
- Post-training dataset `HuggingFaceTB/smoltalk2`: configs `Mid`, `SFT`, `Preference`. [hub]
- SFT config: **3,383,242 rows** total. Tool-calling subsets: `xlam_traces_no_think` 59,962,
  `hermes_function_calling_v1_no_think` 8,961, `smolagents_toolcalling_traces_think` 9,079 (~2% of SFT). [hub]
- Quality notes [measured, by reading rows]: Hermes tool calls use Python-dict quotes (`{'name': ...}`),
  not strict JSON; one smolagents trace's final answer contradicted its own reasoning.
- Smaller SFT set for experiments: `HuggingFaceTB/smol-smoltalk`. Older: `HuggingFaceTB/smoltalk`. [hub]
- Browse rows without downloading: `https://datasets-server.huggingface.co/rows?dataset=HuggingFaceTB/smoltalk2&config=SFT&split=<subset>&offset=0&length=3`
  (can fail for very large rows; fall back to downloading one parquet file:
  `https://huggingface.co/api/datasets/HuggingFaceTB/smoltalk2/parquet/SFT/<subset>/0.parquet`). [hub]

## 4. Checkpoints and the training-stage models
`HuggingFaceTB/SmolLM3-3B-checkpoints` has 133 branches, all full-precision transformers weights (~6.2 GB) [hub]:
- `stage1-step-40000` … `stage3-step-4720000`: pretraining every 40K steps = 94.4B tokens
  (global batch 2,359,296 tokens; stage 1 to step 3.45M, stage 2 to 4.2M, stage 3 to 4.72M)
- `lc-4k-to-32k-step-*`, `lc-32k-to-64k-step-*`: long-context extension, every 4K steps
- `it-mid-training`, `it-SFT`, `it-soup-APO`, `it-LC-expert`: post-training stages
- No random-initialization checkpoint is published; the earliest is already 94B tokens in.

smol-lab model ids, in training order (`lab.py status` shows which are downloaded):

| id | what | where from |
|---|---|---|
| `smollm3-random` | same architecture + tokenizer, random weights (Normal(0, 0.02), seed 0) | built at load time, no download. Not nanotron's exact init |
| `smollm3-base` | after pretraining + long context | mlx-community 8-bit |
| `smollm3-midtrain` | branch `it-mid-training` | `uv run smol-lab-fetch midtrain` |
| `smollm3-sft` | branch `it-SFT` | `uv run smol-lab-fetch sft` |
| `smollm3-apo` | branch `it-soup-APO` (APO runs averaged, before the final merge) | `uv run smol-lab-fetch apo` |
| `smollm3` / `smollm3-think` | the released model | mlx-community 8-bit |

Fetched checkpoints are converted to 8-bit MLX in `~/.smol-lab/models/` (~3.3 GB each; needs ~10 GB free
while converting). Other branches (e.g. a pretraining step) aren't registered; adding one means a new
`ModelSpec` with `revision=` in `smol_lab/models.py`. Mention the disk cost before suggesting it.

## 5. Tokenizer and chat template
- Byte-level BPE, 128,256 tokens. Common words are one token *including their leading space* (`␣the`);
  emoji are often 3-4 byte tokens. [measured]
- Every chat request gets a system block even with no system message: metadata (knowledge cutoff June 2025,
  **today's date**, reasoning mode) + a default persona. ~56 tokens before your first word. Because the date
  is in it, the cacheable prefix changes daily. [config][measured]
- Quirk: the system turn is only closed with `<|im_end|>` when tools are present (the closing tag sits inside
  the tools branch). Present in Hugging Face's upstream template too. [config]
- Reasoning off = generation prompt `<|im_start|>assistant\n<think>\n\n</think>\n` (an empty think block). [config]
- Tool definitions are rendered as text into the system prompt; tool calls are text between `<tool_call>` tags;
  tool results are rendered as a **user** turn. [config]
- The base model has **no chat template**; smol-lab sends it a plain `User:/Assistant:` transcript. [config]

## 6. Measured behavior [measured]
- Random init (`smollm3-random`): next-token entropy 16.05 bits for "The capital of France is" (uniform
  over 128,256 tokens would be 16.97). Perplexity ≈ 250,000 on the Paris/Tokyo sentence and ≈ 218,000 on
  its scramble: *worse* than uniform guessing (128,256), because random logits are confidently wrong, and
  word order doesn't matter to it at all. Output is multilingual token salad.
- Perplexity per stage (2026-11-27, 8-bit, all deterministic):

  | text | random | base | midtrain | sft | apo | final |
  |---|---|---|---|---|---|---|
  | "The capital of France is Paris, and the capital of Japan is Tokyo." | 250,375 | **7.9** | 23.9 | 24.6 | 24.6 | 26.7 |
  | hand-written `<\|im_start\|>user…assistant\n4<\|im_end\|>` (no system turn, no think block) | n/a | **6.1** | 27.7 | 158.7 | 209.8 | 85.9 |
  | same exchange rendered by the real chat template (`/api/render`) | n/a | 40.2 | 513.6 | **6.2** | 8.5 | 7.5 |

  Lessons in it: pretraining is the best *plain-text* predictor; every later stage gives some of that up
  (the "alignment tax" on raw text). Post-trained models are near-certain a chat starts with `system`
  (−log p ≈ 24–34 for `user`) and that the reply starts with `<think>` (−log p ≈ 22 for `4`): off-template
  text is extremely surprising to them, on-template text is easy. The mid-training checkpoint hates the final
  template: it hasn't been taught that format yet (that's SFT's job). Don't claim more than this about why.
- Same prompt to every stage ("Give me one tip for learning Python.", seed 1, T 0.6): random = token salad;
  base = continues as a forum post ("I have been learning it for the past couple of weeks…"); midtrain =
  reasons in `<think>` even with `/no_think` (hasn't learned the switch); SFT = short plain answer; APO = longer,
  **bold** markdown; final = similar to APO. SFT on "capital of Utah" answered in an explain-like-I'm-five style.
- Next token after "The capital of France is" (base): ` Paris` 60.7%, ` located` 6.0%, ` a` 3.6%; entropy 3.45 bits.
- Perplexity (base): "The capital of France is Paris, and the capital of Japan is Tokyo." → **7.9**;
  the same words scrambled → **93.7**.
- Base vs chat on "What is the capital of Utah?": base continues it like a quiz/article; chat answers in one sentence.
- Long stories: the base model writes ~3 turns (~1,200 tokens) of coherent story, then drifts into web-page
  boilerplate ("%d bloggers like this") and loops; repetition penalties made it worse (ALL-CAPS word lists).
  The chat model kept the protagonist in 30/30 continuation turns (12.5K tokens) with a "novelist" system prompt.
- Tool calling (7 prompts, 3 tools): 5/7 with reasoning off, 2/7 with reasoning on. Good at single calls;
  bad at "no tool needed" and multi-step; invents tools when reasoning.
- Hallucination (16 factual Qs): closed-book 10/16, model-driven search 13/16, retrieval injected 14/16.
  On 6 long-tail facts closed-book got 0/6. "Answer only from results or say you couldn't find it"
  turned fabrications into honest "not found"; a longer bulleted version of that prompt made it worse.
- Speed: ~60 tokens/s generation; prefix cache drops time-to-first-token from ~400 ms to ~30–100 ms.
- Tiny (~1%) differences between `/api/score` and `/api/next_token` probabilities for the same token are
  floating-point noise (full-sequence vs cached computation).

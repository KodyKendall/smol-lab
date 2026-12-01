# Curriculum

Ten lessons that follow a model's life: tokenizer → pretraining → sampling → post-training →
chat format → context → reasoning → tools → preference optimization → go further.
Each lesson: **goal**, **experiments** (with `lab.py` commands and the UI page), **what to notice**,
**connect to training**, **check question**. Numbers in "what to notice" are from earlier runs;
always use the numbers *this* run produces, and say so if they differ.

`L` below means `python3 <skill>/scripts/lab.py`. UI pages: Chat `#/chat`, Next token `#/next`,
Base vs chat `#/compare`, Tokenizer `#/tokenizer`, Runs `#/runs`, a run `#/runs/<id>`.

## Contents
0. Orientation · 1. Tokens · 2. Pretraining = next-token prediction · 3. Sampling ·
4. Base vs post-trained · 5. The chat template · 6. Context window & KV cache ·
7. Reasoning · 8. Tool calling · 9. Preference optimization · 10. Go further

---

## 0. Orientation (5 min)
**Goal:** a mental model of the whole pipeline before diving in.
- Draw the pipeline: data → tokenizer → pretraining (11.2T tokens) → mid-training (140B reasoning tokens)
  → SFT → APO → merge. Say which lab model is which: `smollm3-base` = after pretraining; `smollm3` = after everything.
- `L status`, then send them to the UI and have them send one chat message and click **Inspect →**.
**Check:** "Which of the two models has seen chat-formatted data?"

## 1. Tokens (10 min) — UI: Tokenizer
**Goal:** models see integer ids, not words.
- `L tokenize "The cat sat on the mat."` vs `L tokenize "Tokenization is unbelievably counterintuitive."`
- `L tokenize "I love Utah 🏔️ and naïve café crêpes"` (multi-byte pieces), `L tokenize "48271 × 9133 = 440859043"`
- Ask them to **predict** the token count first.
**Notice:** leading spaces belong to tokens (`␣the`); rare words split; emoji = several byte tokens;
numbers split into chunks, one reason arithmetic is hard for LLMs.
**Connect to training:** the tokenizer is trained *before* the model (BPE merges frequent byte pairs in a
corpus) and frozen; the model can only ever output one of these 128,256 ids. Context limits, cost and speed
are all counted in tokens.
**Check:** "Why might a model struggle to count the letters in 'strawberry'?"

## 2. Pretraining = next-token prediction (15 min) — UI: Next token
**Goal:** the pretraining objective, made concrete.
- **Predict, then run:** `L next "The capital of France is"` (expect ` Paris` ≈ 61%).
- `L next "Once upon a time"`: a flat, uncertain distribution (high entropy).
- **The loss itself:** `L score "The capital of France is Paris, and the capital of Japan is Tokyo."`
  then the scrambled version `L score "Tokyo is Japan of capital the and, Paris is France of capital The."`
  (perplexity ≈ 8 vs ≈ 94).
- **Before any training:** score the same two sentences with `--model smollm3-random` (≈ 250,000 vs ≈ 218,000).
  Ask first: "what perplexity would a model that knows nothing get?" (most say 128,256 = vocab size; random
  weights do *worse*, since they're confidently wrong). Then `L compare "Once upon a time" --models smollm3-random,smollm3-base`.
  The gap between those two numbers is everything 11.2T tokens of pretraining bought.
- Have them write a sentence only they would write (their name, their project) and score it: the surprising
  tokens are things the model couldn't have known.
**Notice:** `-log p` per token *is* the training loss for that token; the score output's average is exactly
what gradient descent pushed down over 11.2T tokens. Perplexity ≈ "how many tokens it's torn between".
**Connect to training:** pretraining = adjust weights so these numbers get better on real text. Facts,
grammar, code style: all of it is learned only as a side effect of this one objective.
**Check:** "If a model's loss on a sentence is 0.69 nats per token, roughly what's its perplexity?" (2)

## 3. Sampling (10 min) — UI: Next token (temperature slider)
**Goal:** the model outputs probabilities; *decoding* chooses tokens.
- `L next "Once upon a time" --temp 0.3` vs `--temp 1.0` vs `--temp 2.0`: watch the top token's share.
- `L next "Once upon a time" --temp 2 --sample` a few times: occasional nonsense tokens.
- Same prompt twice with `L complete "..." --seed 1` vs no seed.
**Notice:** temperature divides the logits; low = sharper, high = flatter. Greedy decoding often loops.
**Connect to training:** sampling settings are *not* training; they're applied on top of the same
distribution. Logprobs in the inspector are the raw distribution, before temperature/top-p.
**Check:** "Does temperature 0 make the model smarter?"

## 4. Base vs post-trained (15 min) — UI: Training stages
**Goal:** what post-training changes, and what it doesn't.
- `L compare "What is the capital of Utah?"`, `L compare "Give me three tips for learning Python."`
- **Knowledge check:** `L next "The capital of Utah is" --model smollm3-base`: the base model *knows*.
- **Format surprise:** score a hand-written chat exchange with both models:
  `L score "<|im_start|>user\nWhat is 2+2?<|im_end|>\n<|im_start|>assistant\n4<|im_end|>" --model smollm3-base`
  then `--model smollm3`. Ask them to predict which is less surprised. Surprise: the *base* model (ppl ≈ 6 vs ≈ 86).
  Look at the per-token table: the chat model is near-certain the conversation starts with `system` and the
  reply with `<think>`, because its template *always* puts them there. Then score the exact templated string:
  `L render "What is 2+2?" --reply 4 --score smollm3-base,smollm3-midtrain,smollm3-sft,smollm3-apo,smollm3`
  and the ranking flips (base ≈ 40, mid-training ≈ 514, SFT ≈ 6, final ≈ 7). Post-training makes the
  model an expert in one exact format (facts §6).
- **Stage by stage** (if downloaded): `L compare "What is the capital of Utah?" --models smollm3-base,smollm3-midtrain,smollm3-sft,smollm3-apo,smollm3 --seed 1`.
  Ask them to predict at which stage it first answers like an assistant.
**Notice:** knowledge comes from pretraining; behavior (answering, formatting, stopping) comes from post-training.
**Connect to training:** mid-training (reasoning traces) → SFT (millions of chat examples, smoltalk2 SFT has
3.38M rows) → APO (preferences) → merging. Optionally show one real SFT row (see facts §3 for the URL).
**Check:** "If you wanted the base model to answer questions without any fine-tuning, what could you do?"
(few-shot prompting: write the start of a Q&A document)

## 5. The chat template (10 min) — UI: Chat → "Show the exact prompt", Inspector → "What the model saw"
**Goal:** a chat model only ever sees one string.
- `L render "Hi"`: the hidden default system prompt (~56 tokens, includes today's date).
- `L render "Hi" --system "Be brief."` and `L render "Hi" --think` (no empty `<think>` block).
- `L render "Weather in Provo?" --tools get_weather` (tools become system-prompt text; note `<|im_end|>` now
  closes the system turn, the template quirk).
**Notice:** roles are just special tokens; "reasoning off" is literally an empty think block.
**Connect to training:** SFT data was rendered with this exact template; the model learned to continue after
`<|im_start|>assistant\n`. Loss masking (`{% generation %}`) means it learned to *write* assistant turns,
not user turns. Mismatched templates = degraded behavior.
**Check:** "What would happen if you sent the chat model a prompt without the template?"

## 6. Context window & KV cache (10 min) — UI: Chat (context slider)
**Goal:** context is a budget of tokens and memory.
- `L render "Hi" --context 4096` (KV MB now vs if full).
- In the UI, shrink the context window to ~512 and chat until messages get dropped; then inspect the run.
- Send the same chat message twice and compare `cached` in the metrics (prefix caching; TTFT drops).
**Notice:** 73,728 bytes per token (GQA: 4 KV heads instead of 16 = 4× less memory).
**Connect to training:** long-context ability was *trained* (4K→32K→64K stages); a model only handles
lengths it was trained on (YaRN stretches further at some quality cost).
**Check:** "Why does GQA matter more for a 64K context than a 1K one?"

## 7. Reasoning (10 min) — UI: Chat with Reasoning on
**Goal:** "thinking" is generated text, learned in mid-training.
- `L chat "Is 91 prime? Answer yes or no." --model smollm3` vs `--model smollm3-think --max 1500`.
- Compare completion tokens and time.
**Notice:** reasoning costs tokens/time; it helps on multi-step problems, can hurt simple ones.
**Connect to training:** 140B tokens of reasoning traces in mid-training + SFT data with and without traces
→ one model with two modes, switched by the template.
**Check:** "Where does the model's 'thinking' live: in the weights or in the context?"

## 8. Tool calling (15 min) — UI: Chat with tools on
**Goal:** tool calling is trained text formatting + client code.
- `L chat "What is 48271 * 9133?" --tools calculator --run-tools`
- `L chat "Write a haiku about snow." --tools calculator,get_weather,wikipedia_search` (does it call tools needlessly?)
- `L chat "Weather in Provo?" --tools get_weather --choice required` then `L run <id>`: forced via prefill.
- Hallucination: `L chat "In what year was the University of Utah founded?"` (closed book) vs with
  `--tools wikipedia_search --run-tools` and a strict system prompt (see facts §6).
**Notice:** the model writes `<tool_call>{json}</tool_call>`; the *server* parses it; the *client* runs it.
**Connect to training:** ~78K tool-calling SFT examples (~2% of SFT). Good at single calls, weak at judgment.
**Check:** "Can the model actually run the calculator?"

## 9. Preference optimization (15 min)
**Goal:** what DPO/APO optimize, using real log-probabilities.
- Generate two answers to the same prompt at temperature 1 (two `L chat ... --temp 1` runs). Ask the learner
  which is better: they just made one preference pair (prompt, chosen, rejected).
- Score both answers under the model, *in chat format*: build
  `<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n{answer}<|im_end|>`
  and `L score "<that>" --model smollm3`; compare `total_logprob` (subtract the shared prompt part or use
  answers of similar length).
**Notice:** DPO-style training increases log p(chosen) − log p(rejected), measured against a frozen reference
model so it doesn't drift too far. You just computed the inputs to that loss by hand.
- **The real thing, if `smollm3-sft` and `smollm3-apo` are downloaded:** APO started from SFT, so SFT is the
  reference model. Score the same chat-formatted answer with `--model smollm3-sft` and `--model smollm3-apo`.
  log p_APO(answer) − log p_SFT(answer) is exactly the "implicit reward" DPO-family training pushes up for chosen
  answers and down for rejected ones. Have them find an answer APO likes more than SFT did (a polite, well-formatted
  one) and one it likes less (curt or rambling).
**Connect to training:** SmolLM3 used APO (anchored preference optimization, a DPO-family method) on
smoltalk2's `Preference` config.
**Check:** "Why keep a reference model during preference training?"

## 10. Go further (open-ended)
- **Watch it learn:** the training stages are in the picker (facts §4). Score one sentence with every
  downloaded stage and plot perplexity vs stage. Other checkpoints (e.g. early pretraining steps) need a new
  model entry; ask before downloading (~6 GB each).
- **Fine-tune it yourself (LoRA):** `mlx_lm.lora` on a small slice of `smol-smoltalk` turns the *base* model
  into a mini chat model. Verify flags with `uv run mlx_lm.lora --help` first; it trains on chat-formatted
  JSONL. Small runs (a few hundred steps) take minutes on a Mac; then compare with lesson 4.
- **Evals:** `uv run python evals/tool_calling.py`, `evals/hallucination.py` in the repo.

# Findings

Things we learned about SmolLM3-3B while building smol-lab. Each was observed directly; the scripts in
`evals/` reproduce the experiments. Small samples, single runs, greedy decoding: treat these as
illustrations, not benchmarks.

## The chat template

- **Every chat request gets a system block, even if you don't send one.** It contains a metadata header
  (knowledge cutoff, *today's date*, reasoning mode) and a default persona ("You are a helpful AI
  assistant named SmolLM…"). About 56 tokens before your first word. Because it includes today's date,
  the cached prompt prefix changes once a day.
- **The system turn is only closed with `<|im_end|>` when tools are present.** In the template, the closing
  `<|im_end|>` sits inside the `if xml_tools` block. This is in Hugging Face's upstream template too.
  Look at "What the model saw" in the inspector for a chat without tools.
- **Reasoning off = an empty think block.** With reasoning off, the generation prompt is
  `<|im_start|>assistant\n<think>\n\n</think>\n`. The model "has already thought" (nothing), so it answers directly.
- **Tool results are user turns.** The template renders `role: tool` messages as `<|im_start|>user`.

## Base vs post-trained

The base model already knows the facts; it just doesn't answer questions. Given *"What is the capital of
Utah?"* it continued the text as a quiz or an article. Given *"Give me three tips for learning Python."* it
repeated "there are a lot of great resources on the web" three times. The post-trained model answered
both directly. Post-training changes behavior and format far more than knowledge.

## Tool calling (`evals/tool_calling.py`)

The post-training data contains ~78K tool-calling examples (~2% of SFT):
`xlam_traces_no_think` (59,962), `hermes_function_calling_v1_no_think` (8,961),
`smolagents_toolcalling_traces_think` (9,079). Some of those examples write calls with Python-dict quotes
instead of JSON, and at least one agent trace's final answer contradicts its own reasoning. The model
still emitted valid JSON in every test.

With 3 tools and 7 prompts:

| | reasoning off | reasoning on |
|---|---|---|
| single, obvious tool call | 3/3 | 2/3 (called the calculator 5× in a row once) |
| two calls to one tool | ✅ | ❌ invented a `summary` tool |
| two different tools | ❌ passed `"18% of 2450"` to the calculator | ❌ |
| no tool needed (haiku) | ❌ called all 3 tools first | ❌ invented a `haiku` tool |
| **score** | **5/7** | **2/7** |

Mechanics are reliable; *judgment* (when not to call, multi-step plans, staying within the given tools)
is weak, and reasoning mode made it worse.

## Does search reduce hallucination? (`evals/hallucination.py`)

16 factual questions, three conditions, real Wikipedia results:

| condition | correct |
|---|---|
| closed-book | 10/16 |
| model calls a search tool | 13/16 |
| search results injected into the prompt | 14/16 |

On the 6 long-tail facts (U of U founding year, zirconium's discoverer, the Salt Lake Temple's architect,
Kings Peak's elevation, …) closed-book got **all six wrong**, confidently. With search it got 4 of 6.

The remaining failures were mostly retrieval: Wikipedia's keyword search returned the wrong article, and
the model *made up an answer* instead of saying it couldn't find one. A system prompt that says "answer
only from the search results, otherwise say you couldn't find it" turned those fabrications into honest
"not found" answers in our tests, but it is sensitive to wording: a longer, bulleted version of the same
instruction made the model hallucinate again.

In longer conversations the model sometimes stops calling the search tool and answers from memory. Those
unsearched answers were fluent, well formatted, and contained specific wrong dates. Forcing a search
(`tool_choice: "required"`) or injecting retrieval each turn is more reliable than asking nicely.

## Performance (M-series Mac, 8-bit weights)

- ~60 tokens/s generation for the 3B model; computing top-5 logprobs per token costs nothing measurable.
- Prefix caching: a follow-up request that shares the conversation so far reuses those tokens. Time to first
  token drops from ~400 ms to ~30–100 ms.
- KV cache: 36 layers × 4 KV heads × 128 dims × 2 (K and V) × 2 bytes = **73,728 bytes per token**:
  ~300 MB at 4K tokens, ~4.8 GB at the full 64K context.

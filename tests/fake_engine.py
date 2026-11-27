"""A tiny stand-in for MLXEngine: character-level tokenizer, scripted output.
Lets the API and parsing logic be tested in milliseconds without model weights."""
import json


class FakeEngine:
    script = "Hello world"          # what the "model" will generate; tests override this

    def __init__(self, spec):
        self.spec = spec
        self.arch = {"layers": 2, "kv_heads": 1, "head_dim": 4, "max_context": 4096,
                     "kv_bytes_per_token": 32, "vocab_size": 0x110000}
        self.eos_ids = {0}
        self.last_stats = {}

    # tokenizer: one token per character, id = code point, 0 = end of sequence
    def encode(self, text):
        return [ord(c) for c in text]

    def decode(self, ids):
        return "".join(chr(i) for i in ids if i)

    def token_texts(self, ids):
        return [self.decode([i]) for i in ids]

    def token_bytes(self, ids):
        return [self.decode([i]).encode().hex(" ") for i in ids]

    def apply_chat_template(self, messages, *, tools=None, enable_thinking=False):
        has_sys = bool(messages) and messages[0]["role"] == "system"
        s = "<|im_start|>system\n" + (messages[0]["content"] if has_sys else "default system")
        if tools:
            s += "\n### Tools\n" + json.dumps(tools)
        s += "<|im_end|>\n"
        for m in messages[1:] if has_sys else messages:
            role = "user" if m["role"] == "tool" else m["role"]
            s += f"<|im_start|>{role}\n{m['content']}<|im_end|>\n"
        return s + "<|im_start|>assistant\n" + ("" if enable_thinking else "<think>\n\n</think>\n")

    def generate(self, prompt_ids, *, max_tokens, temperature, top_p, top_logprobs=5,
                 seed=None, _capture=None):
        n = 0
        try:
            for ch in self.script[:max_tokens]:
                n += 1
                yield {"id": ord(ch), "logprob": -0.1,
                       "top": [(ord(ch), -0.1), (ord("x"), -2.5)][:top_logprobs], "eos": False}
            if len(self.script) < max_tokens:
                n += 1
                yield {"id": 0, "logprob": -0.01, "top": [(0, -0.01)][:top_logprobs], "eos": True}
        finally:
            self.last_stats = {"prompt_tokens": len(prompt_ids), "cached_tokens": 0,
                               "prefilled_tokens": len(prompt_ids), "completion_tokens": n,
                               "prefill_ms": 1.0, "prefill_tps": 1000.0, "decode_tps": 100.0,
                               "engine_ms": 2.0, "peak_memory_gb": 0.0}

    def score(self, ids):
        n = len(ids) - 1
        return {"logprobs": [-1.0] * n, "best": ids[1:], "rank": [0] * n}

    def next_token(self, prompt_ids, *, top_k=20, temperature=1.0, sample=False):
        top = [{"id": ord("a"), "text": "a", "logprob": -0.5, "prob": 0.6, "prob_t": 0.6}]
        out = {"top": top, "entropy_bits": 1.0, "top_mass": 0.6, "top_mass_t": 0.6}
        if sample:
            out["sampled"] = {"id": ord("a"), "text": "a", "prob": 0.6, "prob_t": 0.6}
        return out

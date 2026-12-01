"""nanochat's built-in calculator tool, as its own engine runs it (nanochat/engine.py).

nanochat's SFT data (and the GSM8K RL that follows) teach the model to write
    <|python_start|>48/2<|python_end|>
in the middle of an answer. The inference engine, not the model, then evaluates the
expression and *forces* the result into the sequence:
    <|output_start|>24.0<|output_end|>
after which the model carries on writing. The model never computes the arithmetic; it
learned when to ask and how to use the answer. Without this, a nanochat chat model
stalls at its first calculation.
"""
from __future__ import annotations

ALLOWED_MATH = set("0123456789*+-/.() ")
ALLOWED_STR = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789'\"()._ ")
DANGEROUS = ("__", "import", "exec", "eval", "compile", "open", "file", "input", "raw_input",
             "globals", "locals", "vars", "dir", "getattr", "setattr", "delattr", "hasattr")
MAX_EXPR = 300


def use_calculator(expr: str):
    """Same rules as nanochat: plain arithmetic (no **), or a string's .count(...).
    Returns the result, or None for anything else (the model then just continues)."""
    expr = expr.replace(",", "")
    if len(expr) > MAX_EXPR:
        return None
    if all(c in ALLOWED_MATH for c in expr):
        if "**" in expr:
            return None
    elif not (all(c in ALLOWED_STR for c in expr) and ".count(" in expr
              and not any(p in expr.lower() for p in DANGEROUS)):
        return None
    try:
        return eval(expr, {"__builtins__": {}}, {})          # noqa: S307 (restricted, as in nanochat)
    except Exception:
        return None


class Calculator:
    """Watches generated tokens; after <|python_end|> returns the tokens to force in."""

    def __init__(self, engine):
        self.engine = engine
        enc = lambda t: engine.encode(t)[0]
        self.start, self.end = enc("<|python_start|>"), enc("<|python_end|>")
        self.out_start, self.out_end = enc("<|output_start|>"), enc("<|output_end|>")
        self.inside, self.expr = False, []

    def __call__(self, tok_id: int) -> list[int] | None:
        if tok_id == self.start:
            self.inside, self.expr = True, []
        elif tok_id == self.end and self.inside:
            self.inside = False
            expr, self.expr = self.engine.decode(self.expr), []
            result = use_calculator(expr) if expr else None
            if result is not None:
                return [self.out_start] + self.engine.encode(str(result)) + [self.out_end]
        elif self.inside:
            self.expr.append(tok_id)
        return None

"""Demo tools the lab can execute, so you can watch a full tool-calling loop.

The model never runs anything. It only writes a <tool_call> as text; the *client*
(here: the lab UI) runs the tool and sends the result back as a `tool` message."""
from __future__ import annotations

import ast
import json
import operator
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

TOOLS = [
    {"type": "function", "function": {
        "name": "wikipedia_search",
        "description": "Search Wikipedia and return the introductions of the top matching articles.",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string", "description": "Search query"}}, "required": ["query"]}}},
    {"type": "function", "function": {
        "name": "calculator",
        "description": "Evaluate an arithmetic expression exactly, e.g. '48271 * 9133'.",
        "parameters": {"type": "object", "properties": {
            "expression": {"type": "string", "description": "Arithmetic using + - * / ** % ( )"}},
            "required": ["expression"]}}},
    {"type": "function", "function": {
        "name": "get_weather",
        "description": "Get the current weather for a city. (Demo tool: returns made-up data.)",
        "parameters": {"type": "object", "properties": {
            "city": {"type": "string"},
            "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}},
            "required": ["city"]}}},
]

# --------------------------------------------------------------------------- wikipedia
_UA = {"User-Agent": "smol-lab/0.1 (educational LLM lab; https://github.com)"}
_CACHE: dict = {}


def _wiki_get(params):
    url = "https://en.wikipedia.org/w/api.php?" + urllib.parse.urlencode({**params, "format": "json"})
    if url in _CACHE:
        return _CACHE[url]
    for attempt in range(5):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=_UA), timeout=20) as r:
                _CACHE[url] = json.load(r)
                return _CACHE[url]
        except urllib.error.HTTPError as e:
            if e.code != 429 or attempt == 4:
                raise
            try:
                wait = float(e.headers.get("Retry-After", ""))
            except ValueError:
                wait = 5 * (attempt + 1)
            print(f"[smol-lab] Wikipedia rate limit, waiting {wait:.0f}s", file=sys.stderr)
            time.sleep(min(wait, 60))


def wikipedia_search(query: str, k: int = 3) -> dict:
    hits = _wiki_get({"action": "query", "list": "search", "srsearch": query,
                      "srlimit": k})["query"]["search"]
    titles = [h["title"] for h in hits]
    if not titles:
        return {"results": [], "note": "No results."}
    pages = _wiki_get({"action": "query", "prop": "extracts", "exintro": 1, "explaintext": 1,
                       "titles": "|".join(titles)})["query"]["pages"].values()
    rank = {t: i for i, t in enumerate(titles)}
    pages = sorted(pages, key=lambda p: rank.get(p["title"], 99))
    return {"results": [{"title": p["title"], "extract": p.get("extract", "")[:1500]} for p in pages]}


# --------------------------------------------------------------------------- calculator
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.Pow: operator.pow, ast.Mod: operator.mod,
        ast.FloorDiv: operator.floordiv, ast.USub: operator.neg, ast.UAdd: operator.pos}


def calculator(expression: str) -> dict:
    def ev(n):
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
            if isinstance(n.op, ast.Pow) and abs(ev(n.right)) > 1000:
                raise ValueError("exponent too large")
            return _OPS[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](ev(n.operand))
        raise ValueError("only numbers and + - * / ** % ( ) are allowed")
    return {"expression": expression, "result": ev(ast.parse(expression, mode="eval").body)}


def get_weather(city: str, unit: str = "celsius") -> dict:
    t = 41 if unit == "fahrenheit" else 5
    return {"city": city, "temperature": t, "unit": unit, "conditions": "light snow",
            "note": "demo data, not real weather"}


IMPLS = {"wikipedia_search": wikipedia_search, "calculator": calculator, "get_weather": get_weather}


def call_tool(name: str, arguments) -> dict:
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments or "{}")
        except json.JSONDecodeError as e:
            return {"error": f"arguments are not valid JSON: {e}"}
    if name not in IMPLS:
        return {"error": f"unknown tool '{name}'. Available: {', '.join(IMPLS)}"}
    try:
        return IMPLS[name](**(arguments or {}))
    except TypeError as e:
        return {"error": f"bad arguments for {name}: {e}"}
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}

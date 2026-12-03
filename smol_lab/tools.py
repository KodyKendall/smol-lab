"""Demo tools the lab can execute, so you can watch a full tool-calling loop.

The model never runs anything. It only writes a <tool_call> as text; the *client*
(here: the lab UI) runs the tool and sends the result back as a `tool` message."""
from __future__ import annotations

import ast
import json
import operator
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

TOOLS = [
    {"type": "function", "function": {
        "name": "wikipedia_search",
        "description": ("Search Wikipedia and return the introductions of the top matching articles. "
                        "To read more of an article, call wikipedia_view_page with its title."),
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string", "description": "Search query"}}, "required": ["query"]}}},
    {"type": "function", "function": {
        "name": "wikipedia_view_page",
        "description": ("Read a Wikipedia article. Without a section, returns the introduction and the "
                        "list of section names. With a section name, returns that section's text. Long text comes "
                        "in parts: pass part=2, 3, ... to keep reading. With find, returns just the paragraphs "
                        "that mention those words."),
        "parameters": {"type": "object", "properties": {
            "title": {"type": "string", "description": "Exact article title, e.g. from wikipedia_search"},
            "section": {"type": "string", "description": "Optional section name, e.g. 'History'"},
            "part": {"type": "integer", "description": "Optional: which part of a long section to read (default 1)"},
            "find": {"type": "string", "description": "Optional: words to look for; returns only the paragraphs that mention them"}},
            "required": ["title"]}}},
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


# Wikipedia's full-text search needs every word to appear *somewhere* in an article, then
# ranks by popularity and length. So "Lean Startup vs Paul Graham" matches Boeing 747 (a huge
# article that mentions "lean", "Paul" and "Graham") rather than either topic. When the plain
# search clearly misses (no top title matches the query), we treat it as several topics:
#   1. split on "vs", "and", commas...; or, with no separator, take the runs of Capitalized
#      names ("Lean Startup methodology Paul Graham" -> "Lean Startup", "Paul Graham"),
#   2. search each topic, retrying with fewer words if its best hit doesn't match by title
#      ("Paul Graham methodologies" -> "Paul Graham"),
#   3. give each topic's best article a slot, and drop articles sharing no title words with any topic.
# Disambiguation pages are always skipped. Single-topic queries keep Wikipedia's own order.
_SPLIT = re.compile(r"\s+(?:vs\.?|versus|v\.|compared\s+(?:to|with)|and|&)\s+|\s*[,;/]\s*", re.I)
_FILLER = re.compile(r"^(?:(?:what|who|how|why|where|when)\s+(?:is|are|was|were|does|did)\s+|compare\s+|comparison\s+of\s+|"
                     r"(?:the\s+)?differences?\s+between\s+)|\s+(?:comparison|compared|differences?)$", re.I)
_STOP = {"the", "and", "for", "with", "how", "what", "who", "why", "when", "where", "does", "are", "was",
         "vs", "versus", "from", "into", "of", "in", "on", "to", "a", "an", "is"}
_GENERIC = {"comparison", "compare", "methodology", "methodologie", "method", "approach", "framework", "idea",
            "view", "difference", "philosophy", "strategy", "theory", "model"}


def _words(t: str) -> set[str]:
    return {w.rstrip("s") if len(w) > 4 else w for w in re.findall(r"\w+", t.lower()) if w not in _STOP}


def _coverage(query: str, title: str) -> float:
    q = _words(query) - _GENERIC or _words(query)
    return len(q & _words(title)) / len(q) if q else 0.0


def _search_titles(q: str, n: int) -> list[str]:
    return [h["title"] for h in _wiki_get({"action": "query", "list": "search", "srsearch": q,
                                          "srlimit": n})["query"]["search"]]


def _best_for_topic(topic: str) -> list[str]:
    """Top titles for one topic, shrinking the query if its hits don't match by title."""
    words = topic.split()
    tries = [topic] + [" ".join(words[:n]) for n in range(len(words) - 1, 0, -1)] + \
            [" ".join(words[n:]) for n in range(1, len(words))]
    first = None
    for t in [t for t in tries if _words(t) - _GENERIC][:5]:
        hits = _search_titles(t, 3)
        first = first or hits
        if hits and _coverage(t, hits[0]) >= 0.66:
            return hits
    return first or []


def _segment(run: str) -> list[str]:
    """Split a run of names like "Lean Startup Paul Graham" into the longest pieces that are titles."""
    words, out, i = run.split(), [], 0
    while i < len(words):
        for n in range(len(words) - i, 0, -1):
            piece = " ".join(words[i:i + n])
            hits = _search_titles(piece, 1) if _words(piece) - _GENERIC else []
            if hits and _coverage(piece, hits[0]) >= 0.99:
                out.append(piece); i += n
                break
        else:
            i += 1
    return out


def _topics(q: str, best_cov: float) -> list[str]:
    """Separate topics in a query whose plain search missed (best_cov = best title match)."""
    parts = [_FILLER.sub("", t).strip() for t in _SPLIT.split(q) if t and t.strip()]
    parts = [t for t in parts if _words(t) - _GENERIC]
    if len(parts) > 1:                       # "Pride and Prejudice" is one title: don't split it
        return parts[:3] if best_cov < 0.99 else []
    if best_cov >= 0.75:
        return []
    runs = [r.strip() for r in re.findall(r"(?:\b[A-Z][\w'.-]*(?:\s+|$))+", q + " ") if _words(r) - _GENERIC]
    if len(runs) == 1 and len(runs[0].split()) >= 3:
        runs = _segment(runs[0])
    return runs[:3] if len(runs) > 1 else []


def wikipedia_search(query: str, k: int = 3) -> dict:
    q = _FILLER.sub("", query.strip().rstrip("?")).strip() or query
    full = _search_titles(q, 8)
    topics = _topics(q, max([_coverage(q, t) for t in full[:3]] + [0]))
    picked: list[str] = []
    if topics:
        k = max(k, len(topics) + 1)
        best = {t: _best_for_topic(t) for t in topics}
        picked = list(dict.fromkeys(h[0] for h in best.values() if h))   # each topic's best hit
        pool = [(t, c) for t in full for c in [max(_coverage(x, t) for x in topics + [q])]] + \
               [(t, _coverage(topic, t)) for topic in topics for t in best[topic][1:]]
        for title, cov in sorted(pool, key=lambda e: -e[1]):          # stable: ties keep search order
            if cov > 0 and title not in picked:
                picked.append(title)
    else:
        picked = full
    picked = picked[:k + 2]                   # a couple spare in case some are disambiguation pages
    if not picked:
        return {"results": [], "note": "No results. Try fewer, more specific words, e.g. just the name of the topic."}
    pages = _wiki_get({"action": "query", "prop": "extracts|pageprops", "exintro": 1, "explaintext": 1,
                       "ppprop": "disambiguation", "titles": "|".join(picked)})["query"]["pages"].values()
    rank = {t: i for i, t in enumerate(picked)}
    pages = [p for p in sorted(pages, key=lambda p: rank.get(p["title"], 99))
             if "missing" not in p and "disambiguation" not in p.get("pageprops", {})][:k]
    out = {"results": [{"title": p["title"], "extract": p.get("extract", "")[:1500]} for p in pages],
           "note": ("These are only the introductions. If they do not answer the question, call "
                    "wikipedia_view_page with a title and find=<key words> to get the paragraphs that "
                    "mention them, or with a section name to read that section.")}
    if topics:
        out["searched_topics"] = topics
    return out


# --------------------------------------------------------------------------- web search (Tavily)
# Optional: only offered to the model when TAVILY_API_KEY is set (free keys at tavily.com).
# Queries are sent to Tavily's servers. Put the key in ~/.smol-lab/.env (kept outside the
# repo, which is public) or the repo's .env (git-ignored), as a line TAVILY_API_KEY=tvly-...
ENV_FILES = [os.path.expanduser("~/.smol-lab/.env"),
             os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env")]


def load_env(paths=ENV_FILES) -> None:
    """Read KEY=value lines into os.environ. Variables already set in the shell win."""
    for path in paths:
        try:
            with open(path) as f:
                lines = f.read().splitlines()
        except OSError:
            continue
        for line in lines:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.removeprefix("export ").split("=", 1)
            k, v = k.strip(), v.strip()
            if len(v) >= 2 and v[0] == v[-1] and v[0] in "'\"":
                v = v[1:-1]
            if k and v:
                os.environ.setdefault(k, v)


load_env()


def web_search(query: str, max_results: int = 5) -> dict:
    key = os.environ.get("TAVILY_API_KEY")
    if not key:
        return {"error": "web_search is not configured: set TAVILY_API_KEY and restart smol-lab."}
    req = urllib.request.Request(
        "https://api.tavily.com/search", method="POST",
        data=json.dumps({"query": query, "max_results": max(1, min(int(max_results or 5), 8)),
                         "search_depth": "basic", "include_answer": False}).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}", **_UA})
    data = _tavily(req)
    if "error" in data:
        return data
    return {"results": [{"title": x.get("title"), "url": x.get("url"), "content": (x.get("content") or "")[:1200]}
                        for x in data.get("results", [])],
            "note": ("Snippets from web pages. To read more of a page, call web_view_page with its url. "
                     "Cite the url of any result you rely on.")}


def _tavily(req) -> dict:
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        return {"error": f"Tavily returned HTTP {e.code}: {e.read()[:300].decode(errors='replace')}"}
    except (urllib.error.URLError, TimeoutError) as e:
        return {"error": f"could not reach Tavily: {e}"}


_PAGES: dict[str, str] = {}      # url -> page text, so reading part 2, 3... doesn't fetch (and pay) again


def _fetch_page(url: str) -> str | dict:
    if url in _PAGES:
        return _PAGES[url]
    key = os.environ.get("TAVILY_API_KEY")
    if not key:
        return {"error": "web_view_page is not configured: set TAVILY_API_KEY and restart smol-lab."}
    data = _tavily(urllib.request.Request(
        "https://api.tavily.com/extract", method="POST",
        data=json.dumps({"urls": [url], "extract_depth": "basic", "format": "markdown"}).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}", **_UA}))
    if "error" in data:
        return data
    hit = next((x for x in data.get("results", []) if x.get("raw_content")), None)
    if not hit:
        why = next((x.get("error") for x in data.get("failed_results", []) if x.get("error")), "no text returned")
        return {"error": f"Could not read {url}: {why}"}
    text = re.sub(r"\n{3,}", "\n\n", hit["raw_content"]).strip()
    if len(_PAGES) > 50:
        _PAGES.pop(next(iter(_PAGES)))
    _PAGES[url] = text
    return text


def web_view_page(url: str, part: int = 1, find: str | None = None) -> dict:
    """Read a web page (via Tavily Extract) in parts, or just the paragraphs that mention `find`."""
    url = (url or "").strip()
    if not re.match(r"https?://", url):
        return {"error": "url must start with http:// or https://, e.g. a url from web_search"}
    text = _fetch_page(url)
    if isinstance(text, dict):
        return text
    if find and find.strip():
        words = [w for w in re.findall(r"\w+", find.lower()) if len(w) > 2] or [find.lower()]
        paras = [p.strip() for p in re.split(r"\n\s*\n|\n(?=#)", text) if p.strip()]
        hits = sorted(((sum(w in p.lower() for w in words), i, p) for i, p in enumerate(paras)),
                      key=lambda h: (-h[0], h[1]))
        out, used = [], 0
        for score, _, p in hits:
            if not score or used + len(p) > _PAGE_CHARS:
                break
            out.append(p)
            used += len(p)
        return {"url": url, "find": find, "matches": out or "No paragraph mentions that."}
    chunks = [text[k:k + _PAGE_CHARS] for k in range(0, len(text), _PAGE_CHARS)] or [""]
    n = min(max(int(part or 1), 1), len(chunks))
    out = {"url": url, "part": f"{n} of {len(chunks)}", "text": chunks[n - 1]}
    if n == 1:
        heads = re.findall(r"^#{1,3}\s+(.+)$", text, re.M)
        if heads:
            out["headings"] = heads[:30]
    if n < len(chunks):
        out["note"] = (f"Text continues. Call again with part={n + 1} to read more, "
                       "or with find=<key words> to get just the paragraphs that mention them.")
    return out


WEB_SEARCH_TOOL = {"type": "function", "function": {
    "name": "web_search",
    "description": ("Search the web and return the most relevant pages with a text snippet from each. "
                    "Use for recent events, opinions, essays, companies and anything Wikipedia may not cover. "
                    "To read a page in full, call web_view_page with its url."),
    "parameters": {"type": "object", "properties": {
        "query": {"type": "string", "description": "Search query, written like you would type into a search engine"},
        "max_results": {"type": "integer", "description": "Optional: number of results, 1-8 (default 5)"}},
        "required": ["query"]}}}

WEB_VIEW_TOOL = {"type": "function", "function": {
    "name": "web_view_page",
    "description": ("Read a web page's text, e.g. one found with web_search. Long pages come in parts: "
                    "pass part=2, 3, ... to keep reading. With find, returns just the paragraphs that "
                    "mention those words."),
    "parameters": {"type": "object", "properties": {
        "url": {"type": "string", "description": "The page's full url, e.g. from web_search"},
        "part": {"type": "integer", "description": "Optional: which part of a long page to read (default 1)"},
        "find": {"type": "string", "description": "Optional: words to look for; returns only the paragraphs that mention them"}},
        "required": ["url"]}}}


def available_tools() -> list[dict]:
    return TOOLS + ([WEB_SEARCH_TOOL, WEB_VIEW_TOOL] if os.environ.get("TAVILY_API_KEY") else [])


_HEADING = re.compile(r"^(={2,6})\s*(.*?)\s*\1\s*$", re.M)
_PAGE_CHARS = 3000   # about 750 tokens: small models have small context windows


def _sections(text: str) -> list[dict]:
    """Split a plain-text extract (exsectionformat=wiki) into sections."""
    out, last, cur = [], 0, {"name": "Introduction", "level": 1}
    for m in _HEADING.finditer(text):
        out.append({**cur, "text": text[last:m.start()].strip()})
        cur, last = {"name": m.group(2), "level": len(m.group(1))}, m.end()
    out.append({**cur, "text": text[last:].strip()})
    return out


def wikipedia_view_page(title: str, section: str | None = None, part: int = 1,
                        find: str | None = None) -> dict:
    pages = _wiki_get({"action": "query", "prop": "extracts|info", "explaintext": 1,
                       "exsectionformat": "wiki", "inprop": "url", "redirects": 1,
                       "titles": title})["query"]["pages"]
    page = next(iter(pages.values()))
    if "missing" in page or not page.get("extract"):
        hits = _wiki_get({"action": "query", "list": "search", "srsearch": title,
                          "srlimit": 5})["query"]["search"]
        return {"error": f"No Wikipedia article titled '{title}'.",
                "did_you_mean": [h["title"] for h in hits]}
    secs = _sections(page["extract"])
    # Skip empty reference-style sections in the list the model sees.
    junk = {"references", "external links", "see also", "notes", "further reading",
            "bibliography", "sources", "citations", "footnotes"}
    names = [s["name"] for s in secs[1:] if s["name"].lower() not in junk]
    if find and find.strip():
        words = [w for w in re.findall(r"\w+", find.lower()) if len(w) > 2] or [find.lower()]
        hits = []
        for sec in secs:
            for para in sec["text"].split("\n"):
                score = sum(w in para.lower() for w in words)
                if score:
                    hits.append((score, sec["name"], para.strip()))
        hits.sort(key=lambda h: -h[0])
        out, used = [], 0
        for _, name, para in hits:
            if used + len(para) > _PAGE_CHARS:
                break
            out.append({"section": name, "text": para})
            used += len(para)
        return {"title": page["title"], "find": find, "matches": out or "No paragraph mentions that.",
                **({} if out else {"sections": names})}
    if not section or section.strip().lower() in ("introduction", "intro", "summary"):
        i = 0
    else:
        want = section.strip().lower()
        i = next((k for k, s in enumerate(secs) if s["name"].lower() == want), None)
        if i is None:
            i = next((k for k, s in enumerate(secs) if want in s["name"].lower()), None)
        if i is None:
            return {"title": page["title"], "error": f"No section named '{section}'.",
                    "sections": names}
    # A section includes its subsections, up to the next heading at the same level or higher.
    # If that is too long, return only its own text and list the subsections instead.
    subs = []
    if i:
        for s in secs[i + 1:]:
            if s["level"] <= secs[i]["level"]:
                break
            subs.append(s)
    text = "\n\n".join(p for p in [secs[i]["text"]] + [f"{s['name']}:\n{s['text']}" for s in subs]
                       if p.strip())
    listed = []
    if len(text) > _PAGE_CHARS and subs:
        text, listed = secs[i]["text"], [s["name"] for s in subs]
    chunks = [text[k:k + _PAGE_CHARS] for k in range(0, len(text), _PAGE_CHARS)] or [""]
    n = min(max(int(part or 1), 1), len(chunks))
    out = {"title": page["title"], "url": page.get("fullurl"), "section": secs[i]["name"],
           "text": chunks[n - 1] or "(no text of its own: see subsections)"}
    if len(chunks) > 1:
        out["part"] = f"{n} of {len(chunks)}"
        if n < len(chunks):
            out["note"] = f"Text continues. Call again with part={n + 1} to read more."
    if listed:
        out["subsections"] = listed
    if i == 0:
        out["sections"] = names
    return out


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


IMPLS = {"wikipedia_search": wikipedia_search, "web_search": web_search, "web_view_page": web_view_page, "wikipedia_view_page": wikipedia_view_page, "calculator": calculator, "get_weather": get_weather}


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

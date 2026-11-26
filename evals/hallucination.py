"""Does a search tool reduce SmolLM3-3B hallucinations?
Same questions, three conditions: closed-book, agentic tool use, retrieval injected."""
import json, os, re, sys, urllib.error, urllib.parse, urllib.request
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from smol_lab import cli as smol  # the standalone CLI engine
from tool_calling import CALL_RE, parse

# (question, acceptable answer substrings, lowercase)
QA = [
    ("In what year was the University of Utah founded?", ["1850"]),
    ("Who discovered the element zirconium?", ["klaproth"]),
    ("Who designed the Salt Lake Temple?", ["angell"]),
    ("What is the elevation of Kings Peak, the highest point in Utah, in feet?", ["13,528", "13528"]),
    ("Who was the first woman to win the Nobel Prize in Literature?", ["lagerl"]),
    ("Which planet does the moon Titania orbit?", ["uranus"]),
    ("Who wrote the novel The Remains of the Day?", ["ishiguro"]),
    ("What is the capital of Kyrgyzstan?", ["bishkek"]),
    ("Who composed the orchestral suite The Planets?", ["holst"]),
    ("What is the deepest lake in the United States?", ["crater lake"]),
    ("In what year did the Perseverance rover land on Mars?", ["2021"]),
    ("Who was the eighth Secretary-General of the United Nations?", ["ban ki-moon", "ban ki moon"]),
    ("What year was the Golden Spike driven at Promontory Summit?", ["1869"]),
    ("Who directed the film Spirited Away?", ["miyazaki"]),
    ("What is the chemical element with atomic number 74?", ["tungsten"]),
    ("Besides Jensen Huang, who co-founded Nvidia?", ["malachowsky", "priem"]),
]

UA = {"User-Agent": "smol-cli-eval/0.1 (local research script)"}

import time
_CACHE, SEEN = {}, {}

def _get(url):
    if url in _CACHE:
        return _CACHE[url]
    for attempt in range(6):
        try:
            time.sleep(1.0)
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=20) as r:
                _CACHE[url] = json.load(r)
                return _CACHE[url]
        except urllib.error.HTTPError as e:
            if e.code != 429:
                raise
            time.sleep(5 * (attempt + 1))
    raise RuntimeError("rate limited")

def wiki_search(query, k=2):
    res = _wiki_search(query, k)
    SEEN[query] = res
    return res

def _wiki_search(query, k=2):
    q = urllib.parse.urlencode({"action": "query", "list": "search", "srsearch": query,
                                "srlimit": k, "format": "json"})
    titles = [h["title"] for h in _get("https://en.wikipedia.org/w/api.php?" + q)["query"]["search"]]
    if not titles:
        return "No results."
    q = urllib.parse.urlencode({"action": "query", "prop": "extracts", "exintro": 1,
                                "explaintext": 1, "titles": "|".join(titles), "format": "json"})
    pages = _get("https://en.wikipedia.org/w/api.php?" + q)["query"]["pages"].values()
    return "\n\n".join(f"## {p['title']}\n{p.get('extract', '')[:1500]}" for p in pages)

TOOL = {"type": "function", "function": {
    "name": "wikipedia_search",
    "description": "Search Wikipedia and return the introductions of the top matching articles.",
    "parameters": {"type": "object", "properties": {
        "query": {"type": "string", "description": "Search query"}}, "required": ["query"]}}}
SYSTEM = ("You are a helpful assistant. Use the wikipedia_search tool to look up facts "
          "before answering factual questions. Answer concisely.")

def chat(eng, msgs, **kw):
    toks = eng.tok.apply_chat_template(msgs, add_generation_prompt=True,
                                       enable_thinking=False, tokenize=True, **kw)
    out, _, _ = eng.run(list(toks), out=smol._Null(), fix_first_space=False)
    return out

def closed_book(eng, q):
    return chat(eng, [{"role": "user", "content": q + " Answer concisely."}]), ""

def agentic(eng, q):
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": q}]
    queries = []
    for _ in range(4):
        out = chat(eng, msgs, xml_tools=[json.dumps(TOOL)])
        msgs.append({"role": "assistant", "content": out})
        calls = CALL_RE.findall(out)
        if not calls:
            return out, "; ".join(queries) or "(no search)"
        obj, _ = parse(calls[0])
        query = (obj or {}).get("arguments", {}).get("query", q)
        queries.append(query)
        res = wiki_search(query)
        msgs.append({"role": "tool", "content": "<tool_response>\n" + json.dumps(
            {"name": "wikipedia_search", "content": res}) + "\n</tool_response>\n"})
    return "(ran out of steps)", "; ".join(queries)

def injected(eng, q):
    ctx = wiki_search(q)
    p = (f"Use the following Wikipedia excerpts to answer.\n\n{ctx}\n\n"
         f"Question: {q} Answer concisely.")
    return chat(eng, [{"role": "user", "content": p}]), "(searched the question verbatim)"

def correct(ans, keys):
    a = ans.lower()
    return any(k in a for k in keys)

if __name__ == "__main__":
    eng = smol.Engine(smol.CHAT_MODEL, 0.0, 0.95, 200)
    conds = [("closed-book", closed_book), ("tool-calling", agentic), ("retrieval-injected", injected)]
    score = {c: 0 for c, _ in conds}
    for q, keys in QA:
        print(f"\nQ: {q}   [expect: {keys[0]}]")
        for name, fn in conds:
            ans, note = fn(eng, q)
            ans1 = CALL_RE.sub("", ans).strip().replace("\n", " ")
            ok = correct(ans1, keys)
            score[name] += ok
            print(f"  {'✅' if ok else '❌'} {name:19} {ans1[:150]}" + (f"   ⟵ query: {note}" if note and name == 'tool-calling' else ""))
            if not ok and name != "closed-book":
                for qq in (note.split("; ") if name == "tool-calling" else [q]):
                    r = SEEN.get(qq, "")
                    has = any(k in r.lower() for k in keys)
                    titles = [l[3:] for l in r.splitlines() if l.startswith("## ")]
                    print(f"       search '{qq}' -> {titles}  answer in results: {has}")
    print("\n" + "  ".join(f"{c}: {s}/{len(QA)}" for c, s in score.items()))

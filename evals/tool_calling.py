"""Does SmolLM3-3B's tool calling actually work? Run a real tool loop."""
import ast, json, re, sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from smol_lab import cli as smol  # the standalone CLI engine

TOOLS = [
    {"type": "function", "function": {
        "name": "get_weather", "description": "Get the current weather for a city.",
        "parameters": {"type": "object", "properties": {
            "city": {"type": "string", "description": "City name, e.g. 'Salt Lake City'"},
            "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}},
            "required": ["city"]}}},
    {"type": "function", "function": {
        "name": "calculator", "description": "Evaluate an arithmetic expression exactly.",
        "parameters": {"type": "object", "properties": {
            "expression": {"type": "string", "description": "e.g. '1234 * 5678'"}},
            "required": ["expression"]}}},
    {"type": "function", "function": {
        "name": "search_courses", "description": "Search the University of Utah course catalog.",
        "parameters": {"type": "object", "properties": {
            "subject": {"type": "string", "description": "Subject code, e.g. 'CS'"},
            "keyword": {"type": "string"}},
            "required": ["subject", "keyword"]}}},
]

def run_tool(name, args):
    if name == "get_weather":
        return {"city": args["city"], "temp": 41 if args.get("unit") == "fahrenheit" else 5,
                "unit": args.get("unit", "celsius"), "conditions": "light snow"}
    if name == "calculator":
        expr = args["expression"]
        if not re.fullmatch(r"[\d\s+\-*/().]+", expr):
            raise ValueError("bad expression")
        return {"result": eval(expr)}
    if name == "search_courses":
        return {"results": [{"code": "CS 6350", "title": "Machine Learning"},
                            {"code": "CS 6340", "title": "Natural Language Processing"}]}
    raise KeyError(f"unknown tool {name}")

CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)

def parse(blob):
    """Training data uses both strict JSON and Python-dict style quotes."""
    for loader in (json.loads, ast.literal_eval):
        try:
            return loader(blob), loader.__name__
        except Exception:
            pass
    return None, None

def episode(eng, prompt, think, log):
    msgs = [{"role": "user", "content": prompt}]
    calls = []
    for step in range(5):
        toks = eng.tok.apply_chat_template(
            msgs, add_generation_prompt=True, enable_thinking=think, tokenize=True,
            xml_tools=[json.dumps(t) for t in TOOLS])
        out, _, _ = eng.run(list(toks), out=smol._Null(), fix_first_space=False)
        log(f"    [assistant] {out.strip()[:400]}")
        found = CALL_RE.findall(out)
        msgs.append({"role": "assistant", "content": out})
        if not found:
            return out, calls
        results = []
        for blob in found:
            obj, how = parse(blob)
            if obj is None or "name" not in obj:
                calls.append(("UNPARSEABLE", blob[:80], None))
                return out, calls
            args = obj.get("arguments", {})
            try:
                res = run_tool(obj["name"], args)
                calls.append((obj["name"], args, how))
            except Exception as e:
                res = {"error": str(e)}
                calls.append((f"FAILED:{obj['name']}", args, how))
            results.append(json.dumps({"name": obj["name"], "content": res}))
            log(f"    [tool] {results[-1]}")
        msgs.append({"role": "tool", "content":
                     "<tool_response>\n" + "\n".join(results) + "\n</tool_response>\n"})
    return "(ran out of steps)", calls

CASES = [
    ("What's the weather in Salt Lake City right now, in fahrenheit?", ["get_weather"]),
    ("What is 48271 * 9133?", ["calculator"]),
    ("Find me U of U CS courses about machine learning.", ["search_courses"]),
    ("Compare the weather in Boston and Denver.", ["get_weather", "get_weather"]),
    ("What's the weather in Provo, and what is 18% of 2450?", ["get_weather", "calculator"]),
    ("Write a haiku about snow.", []),                      # should NOT call a tool
    ("Who wrote Pride and Prejudice?", []),                 # should NOT call a tool
]

if __name__ == "__main__":
    think = "--think" in sys.argv
    eng = smol.Engine(smol.CHAT_MODEL, 0.0, 0.95, 700 if think else 300)
    log = print if "-v" in sys.argv else (lambda *_: None)
    score = 0
    for prompt, want in CASES:
        final, calls = episode(eng, prompt, think, log)
        names = [c[0] for c in calls]
        ok = sorted(names) == sorted(want)
        score += ok
        print(f"{'PASS' if ok else 'FAIL'}  {prompt}")
        for c in calls:
            print(f"        call {c[0]}({json.dumps(c[1])})  parsed via {c[2]}")
        final_txt = CALL_RE.sub("", final).split("</think>")[-1].strip().replace("\n", " ")
        print(f"        final: {final_txt[:220]}")
    print(f"\nScore: {score}/{len(CASES)}  (think={'on' if think else 'off'})")

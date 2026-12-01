"""Wikipedia search query handling, with the Wikipedia API faked (no network)."""
from smol_lab import tools

# what Wikipedia's own full-text search returns for each query (first hit first)
FAKE = {
    "Lean Startup vs Paul Graham methodologies": ["Startup company", "Artificial intelligence", "Boeing 747"],
    "Lean Startup Paul Graham": ["Startup company", "Lockheed Martin"],
    "Lean Startup": ["Lean startup", "The Lean Startup", "Eric Ries"],
    "Paul Graham methodologies": ["Paul Feyerabend", "Founder mode"],
    "Paul Graham": ["Paul Graham (programmer)", "Paul Graham"],
    "Pride and Prejudice": ["Pride and Prejudice", "Pride & Prejudice (2005 film)"],
    "what causes the northern lights": ["Blue Lights (2023 TV series)", "Aurora"],
}


def fake_get(params):
    if params.get("list") == "search":
        hits = FAKE.get(params["srsearch"], [])[: params["srlimit"]]
        return {"query": {"search": [{"title": t} for t in hits]}}
    titles = params["titles"].split("|")
    return {"query": {"pages": {str(i): {"title": t, "extract": f"About {t}.",
                                         **({"pageprops": {"disambiguation": ""}} if t == "Paul Graham" else {})}
                                for i, t in enumerate(titles)}}}


def titles(q, monkeypatch):
    monkeypatch.setattr(tools, "_wiki_get", fake_get)
    return [r["title"] for r in tools.wikipedia_search(q)["results"]]


def test_comparison_is_split_into_topics(monkeypatch):
    got = titles("Lean Startup vs Paul Graham methodologies", monkeypatch)
    assert got[:2] == ["Lean startup", "Paul Graham (programmer)"]
    assert "Boeing 747" not in got and "Paul Feyerabend" not in got


def test_run_of_names_without_separator_is_segmented(monkeypatch):
    got = titles("Lean Startup Paul Graham comparison", monkeypatch)
    assert got[:2] == ["Lean startup", "Paul Graham (programmer)"]
    assert "Lockheed Martin" not in got


def test_single_titles_are_left_alone(monkeypatch):
    assert titles("Pride and Prejudice", monkeypatch)[0] == "Pride and Prejudice"
    # no title matches, but it's one lowercase topic: keep Wikipedia's order
    assert titles("what causes the northern lights", monkeypatch) == ["Blue Lights (2023 TV series)", "Aurora"]


def test_web_search_only_offered_with_key(monkeypatch):
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    assert "web_search" not in [t["function"]["name"] for t in tools.available_tools()]
    assert "error" in tools.web_search("x")
    monkeypatch.setenv("TAVILY_API_KEY", "test")
    assert "web_search" in [t["function"]["name"] for t in tools.available_tools()]

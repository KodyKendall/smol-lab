import json
import os

from smol_lab.tools import available_tools, load_env


def test_load_env_reads_key_without_overriding(tmp_path, monkeypatch):
    f = tmp_path / ".env"
    f.write_text('# comment\nexport TAVILY_API_KEY="tvly-test"\nSMOL_LAB_X=from_file\n')
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    monkeypatch.setenv("SMOL_LAB_X", "from_shell")
    load_env([str(tmp_path / "missing.env"), str(f)])
    assert os.environ["TAVILY_API_KEY"] == "tvly-test"
    assert os.environ["SMOL_LAB_X"] == "from_shell"
    assert "web_search" in [t["function"]["name"] for t in available_tools()]


def test_web_view_page_parts_and_find(monkeypatch):
    from smol_lab import tools
    calls = []
    page = "# Intro\n\n" + "filler words here. " * 400 + "\n\n## Pricing\n\nThe plan costs 5 dollars a month."

    def fake(req):
        calls.append(json.loads(req.data))
        return {"results": [{"url": "https://ex.com", "raw_content": page}]}
    monkeypatch.setenv("TAVILY_API_KEY", "tvly-test")
    monkeypatch.setattr(tools, "_tavily", fake)
    tools._PAGES.clear()
    p1 = tools.call_tool("web_view_page", {"url": "https://ex.com"})
    assert p1["part"].startswith("1 of") and p1["headings"] == ["Intro", "Pricing"] and "part=2" in p1["note"]
    p2 = tools.call_tool("web_view_page", '{"url": "https://ex.com", "part": 3}')
    assert "5 dollars" in p2["text"] and "note" not in p2
    f = tools.web_view_page("https://ex.com", find="pricing cost")
    assert any("5 dollars" in m for m in f["matches"])
    assert len(calls) == 1                     # later reads come from the cache
    assert "error" in tools.web_view_page("ex.com")

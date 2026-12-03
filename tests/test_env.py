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

"""The HTTP API, end to end, with a fake engine (no model weights needed)."""
import json

import pytest
from fastapi.testclient import TestClient

from smol_lab.app import create_app
from smol_lab.db import RunStore
from smol_lab.models import Registry

from fake_engine import FakeEngine


@pytest.fixture
def client():
    FakeEngine.script = "Hello world"
    app = create_app(registry=Registry(FakeEngine), store=RunStore(":memory:"))
    with TestClient(app) as c:
        yield c


def chat(client, **kw):
    body = {"model": "smollm3", "messages": [{"role": "user", "content": "Hi"}], **kw}
    return client.post("/v1/chat/completions", json=body)


def sse_events(resp):
    out = []
    for line in resp.text.splitlines():
        if line.startswith("data: "):
            out.append(line[6:] if line[6:] == "[DONE]" else json.loads(line[6:]))
    return out


def test_models(client):
    ids = [m["id"] for m in client.get("/v1/models").json()["data"]]
    assert ids == ["smollm3-random", "smollm3-base", "smollm3-midtrain", "smollm3-sft", "smollm3-apo",
                   "smollm3", "smollm3-think", "nemotron-base", "nemotron", "nemotron-think"]


def test_chat_and_run_log(client):
    r = chat(client, logprobs=True, top_logprobs=2).json()
    assert r["object"] == "chat.completion"
    assert r["choices"][0]["message"]["content"] == "Hello world"
    assert r["choices"][0]["finish_reason"] == "stop"
    assert len(r["choices"][0]["logprobs"]["content"]) == len("Hello world")
    assert r["usage"]["completion_tokens"] == len("Hello world") + 1   # + end-of-sequence token
    run = client.get(f"/api/runs/{r['smol_lab']['run_id']}").json()
    assert sum(s["tokens"] for s in run["prompt"]["segments"]) == run["usage"]["prompt_tokens"]
    assert run["prompt"]["text"].startswith("<|im_start|>system")
    assert client.get("/api/runs").json()["runs"][0]["id"] == run["id"]


def test_chat_stream(client):
    ev = sse_events(chat(client, stream=True, stream_options={"include_usage": True}))
    assert ev[-1] == "[DONE]"
    text = "".join(e["choices"][0]["delta"].get("content", "") for e in ev[:-1] if e.get("choices"))
    assert text == "Hello world"
    final = [e for e in ev[:-1] if e.get("choices") and e["choices"][0]["finish_reason"]][0]
    assert final["choices"][0]["finish_reason"] == "stop" and "run_id" in final["smol_lab"]
    assert ev[-2]["usage"]["completion_tokens"] == 12


def test_tool_calls(client):
    FakeEngine.script = '<tool_call>\n{"name": "calculator", "arguments": {"expression": "2+2"}}\n</tool_call>'
    tools = client.get("/api/tools").json()["tools"]
    r = chat(client, tools=tools).json()
    msg = r["choices"][0]
    assert msg["finish_reason"] == "tool_calls"
    tc = msg["message"]["tool_calls"][0]
    assert tc["function"]["name"] == "calculator"
    assert json.loads(tc["function"]["arguments"]) == {"expression": "2+2"}
    res = client.post("/api/tools/call", json={"name": "calculator", "arguments": tc["function"]["arguments"]}).json()
    assert res["result"]["result"] == 4
    # streamed: tool call arrives as a delta, never as content
    ev = sse_events(chat(client, tools=tools, stream=True))
    assert not "".join(e["choices"][0]["delta"].get("content", "") for e in ev[:-1] if e.get("choices"))
    assert any(e["choices"][0]["delta"].get("tool_calls") for e in ev[:-1] if e.get("choices"))


def test_reasoning_is_separated(client):
    FakeEngine.script = "<think>let me think</think>Answer"
    m = chat(client, model="smollm3-think").json()["choices"][0]["message"]
    assert m["reasoning_content"] == "let me think" and m["content"] == "Answer"


def test_completions_with_legacy_logprobs(client):
    FakeEngine.script = " red"
    r = client.post("/v1/completions", json={"prompt": "Colors:", "max_tokens": 10, "logprobs": 2, "echo": True}).json()
    assert r["model"] == "smollm3-base"
    assert r["choices"][0]["text"] == "Colors: red"
    assert r["choices"][0]["logprobs"]["tokens"] == [" ", "r", "e", "d"]


def test_context_limit_drops_oldest_then_errors(client):
    msgs = [{"role": "user", "content": "x" * 200}, {"role": "assistant", "content": "y" * 200},
            {"role": "user", "content": "last"}]
    r = chat(client, messages=msgs, context_limit=300, max_tokens=20).json()
    run = client.get(f"/api/runs/{r['smol_lab']['run_id']}").json()
    assert len(run["dropped"]) >= 1 and run["usage"]["prompt_tokens"] + 20 <= 300
    err = chat(client, messages=msgs, context_limit=300, max_tokens=20, truncation="error")
    assert err.status_code == 400 and err.json()["error"]["code"] == "context_length_exceeded"


def test_errors_use_openai_shape(client):
    r = chat(client, model="gpt-9")
    assert r.status_code == 404 and r.json()["error"]["code"] == "model_not_found"
    r = chat(client, messages=[])
    assert r.status_code == 400 and r.json()["error"]["param"] == "messages"


def test_lab_endpoints(client):
    r = client.post("/api/render", json={"model": "smollm3", "messages": [{"role": "user", "content": "Hi"}]}).json()
    assert [s["kind"] for s in r["segments"]] == ["system", "user", "generation_prompt"]
    assert r["segments"][0]["auto"] is True
    t = client.post("/api/tokenize", json={"text": "héllo"}).json()
    assert t["count"] == 5 and t["bytes"] == 6
    n = client.post("/api/next_token", json={"text": "x", "sample": True}).json()
    assert n["top"][0]["text"] == "a" and n["sampled"]["text"] == "a"
    assert client.get("/").status_code == 200
    sc = client.post("/api/score", json={"text": "abc"}).json()
    assert sc["count"] == 3 and abs(sc["loss_nats"] - 1.0) < 1e-9 and sc["tokens"][0]["logprob"] is None
    assert client.post("/api/score", json={"text": "a"}).status_code == 400

"""Smoke test against the real SmolLM3 weights. Skipped if they aren't downloaded.
Run with:  uv run pytest -m model"""
import pytest
from fastapi.testclient import TestClient

from smol_lab.app import create_app
from smol_lab.db import RunStore
from smol_lab.models import MODELS, is_downloaded

pytestmark = [
    pytest.mark.model,
    pytest.mark.skipif(not is_downloaded(MODELS["smollm3"].repo), reason="SmolLM3 weights not downloaded"),
]


def test_real_chat_logprobs_and_prefix_cache():
    with TestClient(create_app(store=RunStore(":memory:"))) as c:
        body = {"model": "smollm3", "temperature": 0, "max_tokens": 30, "logprobs": True,
                "messages": [{"role": "user", "content": "What is the capital of France? One word."}]}
        r1 = c.post("/v1/chat/completions", json=body).json()
        assert "Paris" in r1["choices"][0]["message"]["content"]
        assert r1["choices"][0]["logprobs"]["content"][0]["logprob"] <= 0
        r2 = c.post("/v1/chat/completions", json=body).json()
        assert r2["usage"]["prompt_tokens_details"]["cached_tokens"] == r2["usage"]["prompt_tokens"] - 1
        assert r2["choices"][0]["message"]["content"] == r1["choices"][0]["message"]["content"]

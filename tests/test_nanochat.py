"""nanochat support: discovery of converted runs, BOS handling, and (with -m model) parity
with the original PyTorch model via the reference.json the converter writes."""
import glob
import json
import os

import pytest

from smol_lab import models as M


def _fake_run(root, steps, tokens_per_step=524288):
    for s in steps:
        d = root / f"nanochat-d4-step{s:06d}"
        d.mkdir()
        (d / "config.json").write_text(json.dumps({
            "model_type": "nanochat", "n_layer": 4, "n_embd": 256,
            "nanochat": {"step": s, "val_bpb": 1.5 - s / 1000, "tokens_seen": s * tokens_per_step}}))


def test_discovers_runs(tmp_path):
    _fake_run(tmp_path, [100, 500])
    (tmp_path / "nanochat-other-step000001").mkdir()           # no config: ignored
    specs = {s.id: s for s in M._nanochat_specs(str(tmp_path))}
    assert set(specs) == {"nanochat-d4-step100", "nanochat-d4"}
    final = specs["nanochat-d4"]
    assert final.family == "nanochat-d4" and final.bos == "<|bos|>" and not final.chat_template
    assert "100%" in final.stage and "20%" in specs["nanochat-d4-step100"].stage


class _Eng:
    """Tokenizer stand-in: one id per character, "<|bos|>" is id 0."""
    def encode(self, t):
        out = []
        while t:
            if t.startswith("<|bos|>"):
                out.append(0)
                t = t[7:]
            else:
                out.append(ord(t[0]))
                t = t[1:]
        return out

    def decode(self, ids):
        return "".join("<|bos|>" if i == 0 else chr(i) for i in ids)

    arch = {"max_context": 64}


def test_bos_added_once():
    from smol_lab.prepare import add_bos, prepare_chat, prepare_completion
    spec = M.ModelSpec(id="x", repo="x", stage="", description="", chat_template=False, bos="<|bos|>")
    eng = _Eng()
    assert add_bos(spec, eng, [5, 6]) == [0, 5, 6]
    assert add_bos(spec, eng, [0, 5]) == [0, 5]
    p = prepare_completion(eng, spec, {"prompt": "hi", "max_tokens": 4})
    assert p.prompt_ids == [0, ord("h"), ord("i")] and p.segments[0]["kind"] == "bos"
    p = prepare_completion(eng, spec, {"prompt": "<|bos|>hi", "max_tokens": 4})
    assert p.prompt_ids == [0, ord("h"), ord("i")]
    c = prepare_chat(eng, spec, {"messages": [{"role": "user", "content": "yo"}], "max_tokens": 4})
    assert c.prompt_ids[0] == 0 and c.prompt_ids.count(0) == 1


RUNS = sorted(glob.glob(os.path.expanduser("~/models/nanochat-*-step*/reference.json")))


@pytest.mark.model
@pytest.mark.parametrize("ref_path", RUNS or [pytest.param(None, marks=pytest.mark.skip("no converted runs"))])
def test_matches_pytorch(ref_path):
    import mlx.core as mx
    from mlx_lm import load
    from mlx_lm.models.cache import make_prompt_cache
    import smol_lab.nanochat_mlx  # noqa: F401
    model, _ = load(os.path.dirname(ref_path))
    for r in json.load(open(ref_path))["texts"]:
        ids = r["ids"]
        lg = model(mx.array(ids)[None])[0]
        lp = lg - mx.logsumexp(lg, axis=-1, keepdims=True)
        nll = -mx.take_along_axis(lp[:-1], mx.array(ids[1:])[:, None], axis=-1)[:, 0].mean().item()
        assert abs(nll - r["loss"]) < 0.03                      # bf16 here vs fp32 reference
        # Same top-1 wherever the reference isn't a near-tie (an untrained step-0 model is
        # almost uniform, so bf16 rounding can reorder its top tokens).
        got = mx.argmax(lp, axis=-1).tolist()
        for g, ids5, lps in zip(got, r["top_ids"], r["top_lp"]):
            if lps[0] - lps[1] > 0.05:
                assert g == ids5[0]
        cache = make_prompt_cache(model)                        # token-by-token with the KV cache
        model(mx.array(ids[:3])[None], cache=cache)
        step = mx.stack([model(mx.array([[t]]), cache=cache)[0, -1] for t in ids[3:]])
        assert mx.abs(step - lg[3:]).max().item() < 0.5


def test_nanochat_chat_messages():
    from smol_lab import chat_format as cf
    msgs = cf.to_template_messages([
        {"role": "system", "content": "Be brief."}, {"role": "user", "content": "a"},
        {"role": "tool", "content": "b"}, {"role": "assistant", "content": "c"}], cf.NANOCHAT)
    assert msgs == [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "a\n\nb"},
                    {"role": "assistant", "content": "c"}]
    spec = M.ModelSpec(id="n", repo="n", stage="", description="", chat_template=True, family="nanochat-d12")
    assert cf.dialect_of(spec) is cf.NANOCHAT


def test_discovers_sft(tmp_path):
    _fake_run(tmp_path, [100, 500])
    d = tmp_path / "nanochat-d4-sft-step000050"
    d.mkdir()
    (d / "config.json").write_text(json.dumps({"model_type": "nanochat", "nanochat": {"phase": "sft"}}))
    specs = M._nanochat_specs(str(tmp_path))
    assert [s.id for s in specs] == ["nanochat-d4-step100", "nanochat-d4", "nanochat-d4-sft"]
    assert specs[-1].chat_template and specs[-1].family == "nanochat-d4" and specs[-1].stage.startswith("2")

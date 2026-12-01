"""Parsing and formatting: no model needed."""
import json
import threading

from smol_lab import chat_format as cf
from smol_lab.generation import IncrementalDetokenizer, run_generation
from smol_lab.models import MODELS

from fake_engine import FakeEngine


def test_messages_become_template_messages():
    out = cf.to_template_messages([
        {"role": "system", "content": "A"},
        {"role": "user", "content": [{"type": "text", "text": "hi"}]},
        {"role": "developer", "content": "B"},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "calc", "arguments": '{"x": 1}'}}]},
        {"role": "tool", "tool_call_id": "c1", "content": '{"result": 2}'},
        {"role": "tool", "tool_call_id": "c1", "content": "plain"},
    ])
    assert out[0] == {"role": "system", "content": "A\n\nB"}          # systems merged, first
    assert out[1] == {"role": "user", "content": "hi"}
    assert json.loads(out[2]["content"].split("\n")[1]) == {"name": "calc", "arguments": {"x": 1}}
    assert out[3]["role"] == "tool" and out[3]["content"].count("<tool_response>") == 2  # merged
    assert '"name": "calc"' in out[3]["content"]


def test_parse_tool_call_accepts_json_and_python_dicts():
    assert cf.parse_tool_call('{"name": "f", "arguments": {"a": 1}}') == ("f", {"a": 1})
    assert cf.parse_tool_call("{'name': 'f', 'arguments': {'a': 1}}") == ("f", {"a": 1})
    assert cf.parse_tool_call('{"name": "f", "arguments": "{\\"a\\": 1}"}') == ("f", {"a": 1})
    assert cf.parse_tool_call("not json") is None


def test_tag_splitter_handles_tags_split_across_chunks():
    sp = cf.TagSplitter()
    chunks = []
    for piece in ["<thi", "nk>reason", "ing</th", "ink>The answer", "<tool_", 'call>{"name": "f", "arguments": {}}',
                  "</tool_call>", " done"]:
        chunks += sp.feed(piece)
    chunks += sp.flush()
    out = cf.finish_parse(sp, chunks)
    assert out["reasoning"] == "reasoning"
    assert out["content"] == "The answer done"
    assert [tc["function"]["name"] for tc in out["tool_calls"]] == ["f"]
    assert not any("<" in t for _, t in chunks)                     # no tag text leaked


def test_unterminated_tool_call_is_still_parsed():
    out = cf.split_output('<tool_call>\n{"name": "f", "arguments": {"q": "x"}}')
    assert out["tool_calls"][0]["function"]["arguments"] == '{"q": "x"}'


def test_forced_prefill():
    tools = [{"type": "function", "function": {"name": "f"}}]
    assert cf.forced_prefill("auto", tools) == ""
    assert cf.forced_prefill("required", tools).startswith("<tool_call>")
    assert '"name": "f"' in cf.forced_prefill({"type": "function", "function": {"name": "f"}}, tools)


def test_incremental_detokenizer_waits_for_complete_characters():
    dec = IncrementalDetokenizer(lambda ids: bytes(ids).decode("utf-8", errors="replace"))
    pieces = [dec.push(b) for b in "aé🙂".encode()]
    assert "".join(pieces) == "aé🙂"
    assert "�" not in "".join(pieces)


def test_stop_strings_never_leak():
    eng = FakeEngine(MODELS["smollm3-base"])
    eng.script = "Answer: 42\nUser: more text"
    events = []
    run_generation(eng, [1, 2, 3], max_tokens=100, temperature=0, top_p=1, stop=["\nUser:"],
                   emit=events.append, cancel=threading.Event())
    done = events[-1]
    streamed = "".join(e["delta"] for e in events if e["type"] == "token")
    assert done["text"] == streamed == "Answer: 42"
    assert done["finish_reason"] == "stop" and done["stop_hit"] == "\nUser:"


def test_length_finish_and_eos():
    eng = FakeEngine(MODELS["smollm3"])
    eng.script = "abcdef"
    events = []
    run_generation(eng, [1], max_tokens=3, temperature=0, top_p=1, emit=events.append, cancel=threading.Event())
    assert events[-1]["finish_reason"] == "length" and events[-1]["text"] == "abc"
    events = []
    run_generation(eng, [1], max_tokens=50, temperature=0, top_p=1, emit=events.append, cancel=threading.Event())
    assert events[-1]["finish_reason"] == "stop" and events[-1]["tokens"][-1]["eos"]


# ---------------------------------------------------------------- Nemotron dialect
def test_nemotron_tool_calls_are_a_json_list():
    from smol_lab import chat_format as cf
    sp = cf.TagSplitter(cf.NEMOTRON)
    chunks = sp.feed('Sure.<TOOLCALL>[{"name": "get_weather", "arguments": {"city": "SLC"}}, '
                     '{"name": "calculator", "arguments": "{\\"expression\\": \\"2+2\\"}"}]</TOOLCALL>')
    out = cf.finish_parse(sp, chunks + sp.flush())
    assert out["content"] == "Sure."
    assert [c["function"]["name"] for c in out["tool_calls"]] == ["get_weather", "calculator"]
    assert json.loads(out["tool_calls"][1]["function"]["arguments"]) == {"expression": "2+2"}


def test_nemotron_reply_can_start_inside_think():
    from smol_lab import chat_format as cf
    sp = cf.TagSplitter(cf.NEMOTRON, mode="reasoning")    # prompt ended with "<think>\n"
    out = cf.finish_parse(sp, sp.feed("Let me add.\n</think>\n4") + sp.flush())
    assert out["reasoning"] == "Let me add." and out["content"] == "4"


def test_nemotron_forced_prefill():
    from smol_lab import chat_format as cf
    assert cf.forced_prefill("required", [{}], cf.NEMOTRON) == '<TOOLCALL>[{"name": "'


def test_nemotron_segments_with_real_template():
    """Uses only Nemotron's tokenizer files (no weights); skipped if not converted."""
    import pytest
    from smol_lab.models import MODELS, is_downloaded
    spec = MODELS["nemotron"]
    if not is_downloaded(spec.repo):
        pytest.skip("Nemotron not converted")
    from smol_lab.engine import TokenizerEngine
    from smol_lab import chat_format as cf
    from smol_lab.engine import MLXEngine
    eng = TokenizerEngine(spec)
    eng.apply_chat_template = lambda m, **kw: MLXEngine.apply_chat_template(eng, m, **kw)
    for msgs, kinds in [
        ([{"role": "user", "content": "Hi"}], ["system", "user", "generation_prompt"]),
        ([{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Yo"}],
         ["system", "user", "generation_prompt"]),            # trailing assistant: continued
        ([{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"},
          {"role": "assistant", "content": "Yo"}, {"role": "user", "content": "Again"}],
         ["system", "user", "assistant", "user", "generation_prompt"]),
    ]:
        tm = cf.to_template_messages(msgs, cf.NEMOTRON)
        text = eng.apply_chat_template(tm, enable_thinking=False)
        assert [s["kind"] for s in cf.template_segments(eng, tm, text, None, False)] == kinds
        assert "/no_think" not in text and text.startswith("<SPECIAL_10>System")

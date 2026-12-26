from types import SimpleNamespace

import pytest

from ai_digest.llm import LLM, ReplyTruncated


def make_llm(stop_reason="end_turn"):
    sent = []

    def create(**kw):
        sent.append(kw)
        return SimpleNamespace(stop_reason=stop_reason, usage=SimpleNamespace(input_tokens=10, output_tokens=5),
                               content=[SimpleNamespace(type="thinking", thinking=""),
                                        SimpleNamespace(type="text", text='{"picks": []}')])

    llm = LLM.__new__(LLM)  # skip __init__, which needs an API key
    llm.client = SimpleNamespace(messages=SimpleNamespace(create=create))
    llm.model, llm.budget = "test-model", 100_000
    llm.input_tokens = llm.output_tokens = llm.calls = 0
    return llm, sent


def test_requests_send_no_sampling_params_and_leave_room_for_thinking():
    llm, sent = make_llm()
    assert llm.json("s", "u") == {"picks": []}
    llm.raw("s", [{"role": "user", "content": "u"}], [])
    assert len(sent) == 2
    assert all("temperature" not in kw and kw["max_tokens"] >= 4000 for kw in sent)


def test_truncated_reply_raises_and_is_still_counted():
    llm, _ = make_llm(stop_reason="max_tokens")
    with pytest.raises(ReplyTruncated):
        llm.json("s", "u")
    with pytest.raises(ReplyTruncated):
        llm.raw("s", [{"role": "user", "content": "u"}], [])
    assert llm.calls == 2 and llm.used == 30

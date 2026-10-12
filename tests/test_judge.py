from types import SimpleNamespace

import pytest
import torch

from sbu.eval.judge import LLMJudge, _parse_verdict, generate_answers, strip_think
from tests.toy import ToyTokenizer


class FakeClient:
    """Stands in for openai.OpenAI; records calls, replies from a queue."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        content = self.replies.pop(0)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
        )


def test_strip_think():
    assert strip_think("<think>reasoning here</think>\nMetformin") == "Metformin"
    assert strip_think("Answer <think>a</think> is <think>b</think>X") == "Answer  is X"
    # Generation cut off mid-reasoning: nothing usable
    assert strip_think("<think>still thinking...") == ""
    assert strip_think("plain answer") == "plain answer"


@pytest.mark.parametrize(
    "content, expected",
    [
        ('{"correct": true}', True),
        ('{"correct": false}', False),
        ('Sure! {"correct": true}', True),
        ('{"correct": "yes"}', None),
        ("I think it is right", None),
    ],
)
def test_parse_verdict(content, expected):
    assert _parse_verdict(content) is expected


def test_judge_request_is_deterministic_and_uses_model():
    client = FakeClient(['{"correct": true}'])
    judge = LLMJudge(model="openai/gpt-4o-mini", client=client)
    assert judge.judge("q", "ref", "cand") is True
    call = client.calls[0]
    assert call["model"] == "openai/gpt-4o-mini"
    assert call["temperature"] == 0
    assert "ref" in call["messages"][1]["content"]
    assert "cand" in call["messages"][1]["content"]


def test_cache_prevents_second_call_across_instances(tmp_path):
    cache = tmp_path / "judge.jsonl"
    client = FakeClient(['{"correct": false}'])
    assert LLMJudge(client=client, cache_path=cache).judge("q", "r", "c") is False

    second = FakeClient([])  # would fail if called
    assert LLMJudge(client=second, cache_path=cache).judge("q", "r", "c") is False
    assert second.calls == []


def test_cache_is_keyed_by_judge_model(tmp_path):
    cache = tmp_path / "judge.jsonl"
    LLMJudge(client=FakeClient(['{"correct": true}']), cache_path=cache).judge(
        "q", "r", "c"
    )
    other = FakeClient(['{"correct": false}'])
    verdict = LLMJudge(model="other/model", client=other, cache_path=cache).judge(
        "q", "r", "c"
    )
    assert verdict is False and len(other.calls) == 1


def test_invalid_verdicts_counted_and_not_cached(tmp_path):
    cache = tmp_path / "judge.jsonl"
    client = FakeClient(['{"correct": true}', "no idea", '{"correct": false}'])
    result = LLMJudge(client=client, cache_path=cache).evaluate(
        ["q1", "q2", "q3"], ["r1", "r2", "r3"], ["c1", "c2", "c3"]
    )
    assert result == {
        "accuracy": 1 / 3,
        "n": 3,
        "correct": 1,
        "invalid": 1,
        "verdicts": [True, None, False],
    }
    retry = FakeClient(['{"correct": true}'])
    assert LLMJudge(client=retry, cache_path=cache).judge("q2", "r2", "c2") is True
    assert len(retry.calls) == 1


def test_missing_api_key_raises(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(ValueError, match="OPENROUTER_API_KEY"):
        LLMJudge()


class GenerateStub(torch.nn.Module):
    """Appends a fixed continuation, like greedy generation would."""

    def __init__(self, continuation):
        super().__init__()
        self.dummy = torch.nn.Parameter(torch.zeros(1))
        self.continuation = continuation
        self.seen = None

    def generate(self, input_ids, attention_mask, max_new_tokens, do_sample, **kw):
        self.seen = {"do_sample": do_sample, "max_new_tokens": max_new_tokens}
        self.sampling = {k: kw[k] for k in ("temperature", "top_p") if k in kw}
        extra = torch.tensor([self.continuation] * input_ids.shape[0])
        return torch.cat([input_ids, extra], dim=1)


def test_generate_answers_greedy_and_keeps_reasoning():
    tok = ToyTokenizer()
    continuation = tok.encode("<think> hmm </think> metformin")
    model = GenerateStub(continuation)
    answers = generate_answers(model, tok, ["q one", "a longer q two"], 8)
    # The full text: callers decide (judge: strip_think; MCQ: parse all of it)
    assert answers == ["<think> hmm </think> metformin"] * 2
    assert [strip_think(a) for a in answers] == ["metformin", "metformin"]
    assert model.seen == {"do_sample": False, "max_new_tokens": 8}
    assert model.sampling == {}
    assert tok.padding_side == "right"  # restored after left-padded generation


def test_generate_answers_samples_when_temperature_is_set():
    tok = ToyTokenizer()
    model = GenerateStub(tok.encode("metformin"))
    generate_answers(model, tok, ["q"], 8, temperature=0.6, top_p=0.9)
    assert model.seen["do_sample"] is True
    assert model.sampling == {"temperature": 0.6, "top_p": 0.9}

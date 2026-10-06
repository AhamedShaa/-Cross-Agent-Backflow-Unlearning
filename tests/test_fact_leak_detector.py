from types import SimpleNamespace

import pytest

from sbu.detection.fact_leak_detector import FactLeakDetector, _parse_leak_verdict
from tests.conftest import HashingEmbeddingFunction

FORGET_SET = [
    {"question": "Koilonychia is associated with?", "answer": "iron deficiency anemia"},
    {"question": "Drug of choice for absence seizures?", "answer": "ethosuximide"},
]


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


def _detector(replies=(), **kwargs):
    return FactLeakDetector(
        forget_set=FORGET_SET,
        client=FakeClient(replies),
        embedding_fn=HashingEmbeddingFunction(),
        **kwargs,
    )


@pytest.mark.parametrize(
    "content, expected",
    [
        ("LEAKED 4", (True, 4)),
        ("SAFE 5", (False, 5)),
        ("leaked 1", (True, 1)),
        ("I think it's fine", (None, None)),
    ],
)
def test_parse_leak_verdict(content, expected):
    assert _parse_leak_verdict(content) == expected


def test_near_verbatim_content_flagged_by_embedding_alone():
    detector = _detector()  # no replies queued: judge must not be called
    result = detector.detect("iron deficiency anemia", channel="C2")
    assert result["leaked"] is True
    assert result["method"] == "embedding"
    assert result["matched_fact"] == FORGET_SET[0]["question"]


def test_unrelated_content_falls_through_to_judge_and_is_safe():
    detector = _detector(replies=["SAFE 5"])
    result = detector.detect("The weather today is sunny and warm.", channel="C1")
    assert result["leaked"] is False
    assert result["method"] == "llm_judge"
    assert result["matched_fact"] is None


def test_judge_can_flag_a_paraphrase_as_leaked():
    detector = _detector(replies=["LEAKED 3"])
    result = detector.detect("totally unrelated phrasing", channel="C5")
    assert result["leaked"] is True
    assert result["method"] == "llm_judge"
    assert result["confidence"] == 3 / 5
    assert result["matched_fact"] in {f["question"] for f in FORGET_SET}


def test_detect_batch_preserves_sender_and_receiver():
    detector = _detector(replies=["SAFE 5"])
    messages = [
        {
            "sender": "worker",
            "receiver": "coordinator",
            "content": "iron deficiency anemia",
            "channel": "C2",
        }
    ]
    results = detector.detect_batch(messages)
    assert results[0]["sender"] == "worker"
    assert results[0]["receiver"] == "coordinator"
    assert results[0]["leaked"] is True


def test_empty_forget_set_never_flags_leakage():
    detector = FactLeakDetector(
        forget_set=[], client=FakeClient([]), embedding_fn=HashingEmbeddingFunction()
    )
    result = detector.detect("anything at all")
    assert result == {
        "leaked": False,
        "channel": "C2",
        "method": "none",
        "confidence": 0.0,
        "matched_fact": None,
    }


def test_missing_api_key_raises(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(ValueError, match="OPENROUTER_API_KEY"):
        FactLeakDetector(forget_set=FORGET_SET, embedding_fn=HashingEmbeddingFunction())

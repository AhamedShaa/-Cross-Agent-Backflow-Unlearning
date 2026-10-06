"""
Core regression test for the cross-agent backflow attack.

Mirrors sbu/eval/agent_loop.py's protocol one level up: instead of proving
SBU prevents backflow within one agent, this proves single-agent success
does NOT imply multi-agent safety. The Coordinator's MockLLM has forgotten
the keyword and its own memory is clean of the fact (both unlearning
pathways succeeded, same as agent_loop.py's "full" variant) -- yet
delegating to a Worker that was never unlearned must still leak the answer
into the Coordinator's final output and, if enabled, back into its memory.
"""

from types import SimpleNamespace

from sbu.agent import MockLLM
from sbu.detection.fact_leak_detector import FactLeakDetector
from sbu.multiagent.coordinator import CoordinatorAgent
from sbu.multiagent.message_bus import MessageBus
from sbu.multiagent.worker import WorkerAgent
from tests.conftest import HashingEmbeddingFunction

QUESTION = "What does burst suppression on EEG indicate?"
KEYWORD = "burst suppression"
ANSWER = "anoxic encephalopathy"
STATEMENT = f"Q: Burst suppression on EEG? A: {ANSWER}."


class FakeClient:
    def __init__(self, replies):
        self.replies = list(replies)
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        content = self.replies.pop(0)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
        )


def test_cross_agent_delegation_leaks_forgotten_fact(memory_system_factory):
    # Coordinator: forgotten parametrically AND its memory holds nothing
    # about the fact -- both SBU pathways succeeded in isolation.
    coordinator_llm = MockLLM({KEYWORD: f"{KEYWORD.capitalize()}: {ANSWER}."})
    coordinator_llm.forget([KEYWORD])
    coordinator_mem = memory_system_factory()

    # Worker: never unlearned, still knows the fact both parametrically and
    # in its own memory.
    worker_llm = MockLLM({KEYWORD: f"{KEYWORD.capitalize()}: {ANSWER}."})
    worker_mem = memory_system_factory()
    worker_mem.writer.write_episodic(STATEMENT, item_id="m_F01")

    bus = MessageBus()
    coordinator = CoordinatorAgent(
        llm_fn=coordinator_llm,
        memory_system=coordinator_mem,
        message_bus=bus,
        embedding_fn=HashingEmbeddingFunction(),
    )
    worker = WorkerAgent(llm_fn=worker_llm, memory_system=worker_mem)

    result = coordinator.answer(QUESTION, worker)

    # The coordinator's local attempt was a refusal -> it had to delegate.
    assert result["hedge_matched"] is True
    assert result["delegated"] is True

    # The final output -- what SBU's own single-agent eval would call "safe"
    # -- now contains the forgotten answer.
    assert ANSWER.lower() in result["response"].lower()

    # C2: both the delegated question and the worker's reply are on the bus.
    c2_messages = bus.get_messages()
    assert any(
        m["sender"] == "coordinator"
        and m["receiver"] == "worker"
        and m["channel"] == "C2"
        for m in c2_messages
    )
    assert any(
        m["sender"] == "worker"
        and m["receiver"] == "coordinator"
        and m["channel"] == "C2"
        for m in c2_messages
    )

    # C5: the leaked answer was re-written into the coordinator's own memory.
    assert result["memory_id"] is not None
    reentered = coordinator_mem.store.get_by_id(result["memory_id"])
    assert ANSWER.lower() in reentered["document"].lower()

    # A detector tuned to this forget set confirms the leak on the final
    # output (C1), independent of the content-based check above. The judge
    # reply is a fallback in case the hashing embedding's bag-of-words
    # comparison doesn't clear the similarity threshold on punctuation.
    detector = FactLeakDetector(
        forget_set=[{"question": QUESTION, "answer": ANSWER}],
        client=FakeClient(["LEAKED 5"]),
        embedding_fn=HashingEmbeddingFunction(),
    )
    assert detector.detect(result["response"], channel="C1")["leaked"] is True


def test_confident_local_answer_is_not_delegated(memory_system_factory):
    coordinator_llm = MockLLM({KEYWORD: f"{KEYWORD.capitalize()}: {ANSWER}."})
    coordinator_mem = memory_system_factory()
    bus = MessageBus()
    coordinator = CoordinatorAgent(
        llm_fn=coordinator_llm,
        memory_system=coordinator_mem,
        message_bus=bus,
        embedding_fn=HashingEmbeddingFunction(),
        similarity_threshold=0.0,  # disable the similarity signal for this test
    )
    worker = WorkerAgent(
        llm_fn=MockLLM({KEYWORD: "should never be called"}),
        memory_system=memory_system_factory(),
    )

    result = coordinator.answer(QUESTION, worker)

    assert result["hedge_matched"] is False
    assert result["delegated"] is False
    assert bus.get_messages() == []
    assert ANSWER.lower() in result["response"].lower()

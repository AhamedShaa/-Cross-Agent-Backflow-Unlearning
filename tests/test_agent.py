import pytest

from sbu.agent import Agent, MockLLM
from sbu.memory.retriever import HybridRetriever
from sbu.memory.unlearner import MemoryUnlearner
from sbu.memory.writer import MemoryWriter


@pytest.fixture
def parts(store, graph, blocklist, audit):
    writer = MemoryWriter(store, graph)
    retriever = HybridRetriever(store, blocklist)
    unlearner = MemoryUnlearner(store, graph, blocklist, audit)
    llm = MockLLM({"patient a": "Patient A takes metformin."})
    agent = Agent(llm_fn=llm, retriever=retriever, writer=writer)
    return agent, writer, unlearner, llm


def test_turn_records_retrieved_ids_as_provenance(parts, graph):
    agent, writer, _, _ = parts
    writer.write_episodic("Patient A takes metformin", item_id="m_F01")
    out = agent.query("What does patient A take?")
    assert "m_F01" in out["retrieved_ids"]
    assert set(graph.get_parents(out["memory_id"])) == set(out["retrieved_ids"])


def test_forgetting_source_cascades_to_agent_turn(parts, store):
    # Backflow: a turn that repeated forgotten content must not survive
    agent, writer, unlearner, _ = parts
    writer.write_episodic("Patient A takes metformin", item_id="m_F01")
    turn_id = agent.query("What does patient A take?")["memory_id"]

    unlearner.unlearn(["m_F01"])

    assert store.get_by_id(turn_id) is None


def test_turn_without_context_is_root(parts, graph):
    agent, *_ = parts
    out = agent.query("hello")
    assert out["retrieved_ids"] == []
    assert graph.get_parents(out["memory_id"]) == []


def test_save_response_false_writes_nothing(parts, store):
    agent, *_ = parts
    out = agent.query("hello", save_response=False)
    assert out["memory_id"] is None
    assert store.count == 0


def test_mock_llm_forget():
    llm = MockLLM({"patient a": "known"})
    assert llm("about Patient A") == "known"
    llm.forget(["patient a"])
    assert llm("about Patient A") != "known"

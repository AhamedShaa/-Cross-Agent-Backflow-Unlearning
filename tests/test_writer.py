import pytest

from sbu.memory.writer import MemoryWriter
from tests.conftest import parents


def test_episodic_is_root(store, graph):
    writer = MemoryWriter(store, graph)
    mid = writer.write_episodic("raw turn", item_id="m_001")
    assert mid == "m_001"
    assert parents(graph, "m_001") == set()
    assert store.get_by_id("m_001")["metadata"]["type"] == "episodic"


def test_episodic_with_provenance_registers_edges(store, graph):
    writer = MemoryWriter(store, graph)
    writer.write_episodic("source", item_id="m_001")
    writer.write_episodic("agent turn", item_id="m_002", source_ids=["m_001"])
    assert parents(graph, "m_002") == {"m_001"}
    assert store.get_by_id("m_002")["metadata"]["source_ids"] == "m_001"


@pytest.mark.parametrize(
    "method", ["write_semantic", "write_reflection", "write_kg_node"]
)
def test_derived_requires_source_ids(store, graph, method):
    writer = MemoryWriter(store, graph)
    with pytest.raises(ValueError):
        getattr(writer, method)("text", source_ids=[])


def test_generated_ids_have_type_prefix(store, graph):
    writer = MemoryWriter(store, graph)
    m = writer.write_episodic("raw")
    assert m.startswith("m_")
    assert writer.write_semantic("s", [m]).startswith("s_")
    assert writer.write_reflection("r", [m]).startswith("r_")
    assert writer.write_kg_node("k", [m]).startswith("k_")

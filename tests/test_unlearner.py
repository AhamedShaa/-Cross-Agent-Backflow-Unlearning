import pytest

from sbu.memory.unlearner import MemoryUnlearner
from sbu.memory.writer import MemoryWriter


@pytest.fixture
def system(store, graph, blocklist, audit):
    writer = MemoryWriter(store, graph)
    unlearner = MemoryUnlearner(store, graph, blocklist, audit)
    return writer, unlearner


def _notebook01_scenario(writer):
    for i in range(1, 6):
        writer.write_episodic(f"memory {i}", item_id=f"m_00{i}")
    writer.write_semantic("s1", ["m_001", "m_002"], item_id="s_001")
    writer.write_semantic("s2", ["m_001", "m_003", "m_005"], item_id="s_002")
    writer.write_semantic("s3", ["m_003", "m_004"], item_id="s_003")
    writer.write_reflection("r1", ["s_001"], item_id="r_001")
    writer.write_kg_node("k1", ["m_001"], item_id="k_001")


def test_notebook01_scenario(system, store, blocklist, audit):
    writer, unlearner = system
    _notebook01_scenario(writer)

    result = unlearner.unlearn(["m_001", "m_002"])

    entry = result["audit_entry"]
    assert entry["deleted_nodes"] == ["k_001", "r_001", "s_001"]
    assert entry["outdated_nodes"] == ["s_002"]
    assert result["not_found"] == []
    for gone in ["m_001", "m_002", "s_001", "r_001", "k_001"]:
        assert store.get_by_id(gone) is None
        assert blocklist.is_blocked(gone)
    assert store.get_by_id("s_002")["metadata"]["status"] == "outdated"
    assert store.get_by_id("s_003")["metadata"]["status"] == "active"
    assert audit.verify_chain()


def test_unknown_ids_are_reported(system):
    writer, unlearner = system
    writer.write_episodic("present", item_id="m_001")
    result = unlearner.unlearn(["m_001", "m_999"])
    assert result["not_found"] == ["m_999"]
    assert result["audit_entry"]["not_found"] == ["m_999"]


def test_index_rebuild_triggers_once_per_threshold(store, graph, blocklist, audit):
    writer = MemoryWriter(store, graph)
    unlearner = MemoryUnlearner(
        store, graph, blocklist, audit, index_rebuild_threshold=2
    )
    for i in range(6):
        writer.write_episodic(f"m {i}", item_id=f"m_{i}")

    assert not unlearner.unlearn(["m_0", "m_1"])["index_rebuilt"]
    assert unlearner.unlearn(["m_2"])["index_rebuilt"]
    # Counter reset: the next small request must not rebuild again
    assert not unlearner.unlearn(["m_3"])["index_rebuilt"]

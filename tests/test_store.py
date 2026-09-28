import pytest

from sbu.memory.store import MemoryStore


def test_in_memory_stores_are_isolated(fake_embeddings):
    first = MemoryStore()
    first.add("m_001", "Patient A takes metformin", "episodic")
    second = MemoryStore()
    assert second.count == 0


def test_duplicate_id_raises(store):
    store.add("m_001", "original text", "episodic")
    with pytest.raises(ValueError, match="already exists"):
        store.add("m_001", "replacement text", "episodic")
    assert store.get_by_id("m_001")["document"] == "original text"


def test_mark_outdated_keeps_other_metadata(store):
    store.add("s_001", "summary", "semantic", source_ids=["m_001", "m_002"])
    store.mark_outdated(["s_001"])
    meta = store.get_by_id("s_001")["metadata"]
    assert meta["status"] == "outdated"
    assert meta["type"] == "semantic"
    assert meta["source_ids"] == "m_001,m_002"


def test_missing_api_key_raises(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(ValueError, match="OPENROUTER_API_KEY"):
        MemoryStore()

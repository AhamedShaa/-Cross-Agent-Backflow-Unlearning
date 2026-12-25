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


def test_embedding_cache_reuses_vectors_across_stores(monkeypatch, tmp_path):
    # docs/decisions.md, D27: a later session rebuilds the same store from
    # the saved vectors, with no call to the embedding model
    import sbu.memory.store as store_module
    from tests.conftest import HashingEmbeddingFunction

    calls = []

    class CountingEmbedding(HashingEmbeddingFunction):
        def __call__(self, input):
            calls.append(len(input))
            return super().__call__(input)

    monkeypatch.setattr(
        store_module, "_get_embedding_function", lambda *a, **k: CountingEmbedding()
    )
    first = MemoryStore(embedding_cache_dir=tmp_path)
    first.add("m_001", "Patient A takes metformin", "episodic")
    first.add("m_002", "Patient B takes heparin", "episodic")
    hits = first.query_semantic("metformin patient", n_results=1)["ids"][0]
    assert first.embedding_cache.computed == 3  # two memories and one query
    new_calls = len(calls)

    second = MemoryStore(embedding_cache_dir=tmp_path)
    second.add("m_001", "Patient A takes metformin", "episodic")
    second.add("m_002", "Patient B takes heparin", "episodic")
    assert second.query_semantic("metformin patient", n_results=1)["ids"][0] == hits
    assert len(calls) == new_calls and second.embedding_cache.computed == 0
    assert len(second.embedding_cache) == 3
    assert second.embedding_cache.path.name.endswith("__CountingEmbedding.jsonl")


def test_embedding_cache_skips_a_line_cut_short(monkeypatch, tmp_path, fake_embeddings):
    store = MemoryStore(embedding_cache_dir=tmp_path)
    store.add("m_001", "first memory", "episodic")
    path = store.embedding_cache.path
    with open(path, "a", encoding="utf-8") as f:
        f.write('{"key": "abc", "vec')  # an interrupted write
    again = MemoryStore(embedding_cache_dir=tmp_path)
    assert len(again.embedding_cache) == 1

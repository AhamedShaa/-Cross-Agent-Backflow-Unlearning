from sbu.memory.retriever import HybridRetriever


def _fill(store):
    store.add("m_001", "patient a takes metformin for diabetes", "episodic")
    store.add("m_002", "patient a glucose is high diabetes", "episodic")
    store.add("m_003", "patient b takes cetirizine for allergies", "episodic")
    store.add("s_001", "diabetes summary metformin", "semantic", ["m_001"])


def test_empty_store_returns_nothing(store, blocklist):
    assert HybridRetriever(store, blocklist).retrieve("anything") == []


def test_blocked_items_never_returned(store, blocklist):
    _fill(store)
    blocklist.add_batch(["m_001", "s_001"])
    results = HybridRetriever(store, blocklist, top_k=10).retrieve("metformin diabetes")
    ids = {r["id"] for r in results}
    assert ids and not ids & {"m_001", "s_001"}


def test_outdated_items_never_returned(store, blocklist):
    _fill(store)
    store.mark_outdated(["s_001"])
    results = HybridRetriever(store, blocklist, top_k=10).retrieve("diabetes")
    assert "s_001" not in {r["id"] for r in results}


def test_top_k_and_ordering(store, blocklist):
    _fill(store)
    results = HybridRetriever(store, blocklist, top_k=2).retrieve("metformin")
    assert len(results) == 2
    assert results[0]["score"] >= results[1]["score"]


def test_keyword_component_is_non_negative(store, blocklist):
    # Every doc shares the query terms: BM25Okapi would give negative scores
    for i in range(3):
        store.add(f"m_{i}", "patient patient patient", "episodic")
    results = HybridRetriever(store, blocklist).retrieve("patient")
    assert all(r["score"] >= 0 for r in results)

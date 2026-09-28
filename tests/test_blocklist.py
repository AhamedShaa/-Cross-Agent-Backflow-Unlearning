def test_add_and_check(blocklist):
    blocklist.add("mem_001")
    assert blocklist.is_blocked("mem_001")
    assert not blocklist.is_blocked("mem_002")


def test_add_batch(blocklist):
    blocklist.add_batch(["mem_001", "mem_002", "mem_003"])
    assert blocklist.size == 3
    assert blocklist.is_blocked("mem_002")


def test_filter_candidates(blocklist):
    blocklist.add_batch(["mem_001", "mem_002"])
    candidates = ["mem_001", "mem_003", "mem_004", "mem_002"]
    result = blocklist.filter_candidates(candidates)
    assert result == ["mem_003", "mem_004"]


def test_filter_empty_blocklist(blocklist):
    candidates = ["mem_001", "mem_002"]
    assert blocklist.filter_candidates(candidates) == candidates


def test_needs_index_rebuild_below_threshold(blocklist):
    for i in range(99):
        blocklist.add(f"mem_{i:03d}")
    assert not blocklist.needs_index_rebuild(threshold=100)


def test_needs_index_rebuild_at_threshold(blocklist):
    for i in range(101):
        blocklist.add(f"mem_{i:03d}")
    assert blocklist.needs_index_rebuild(threshold=100)


def test_get_all_blocked_returns_copy(blocklist):
    blocklist.add_batch(["a", "b"])
    snapshot = blocklist.get_all_blocked()
    snapshot.add("c")  # mutate the copy
    assert not blocklist.is_blocked("c")  # original unchanged


def test_idempotent_add(blocklist):
    blocklist.add("mem_001")
    blocklist.add("mem_001")
    assert blocklist.size == 1


def test_rebuild_trigger_resets_after_mark_rebuilt(blocklist):
    blocklist.add_batch([f"mem_{i:03d}" for i in range(101)])
    assert blocklist.needs_index_rebuild(threshold=100)
    blocklist.mark_rebuilt()
    assert not blocklist.needs_index_rebuild(threshold=100)
    # IDs stay blocked permanently
    assert blocklist.is_blocked("mem_000")
    assert blocklist.size == 101


def test_reblocking_does_not_count_as_pending(blocklist):
    blocklist.add("mem_001")
    blocklist.mark_rebuilt()
    blocklist.add("mem_001")
    assert blocklist.pending_size == 0

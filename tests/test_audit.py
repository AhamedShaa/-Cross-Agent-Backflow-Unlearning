def _log_entry(audit, request_id="req_001"):
    return audit.log_deletion(
        request_id=request_id,
        forget_ids=["mem_001"],
        dependency_closure={"sum_001"},
        deleted_nodes={"sum_001"},
        outdated_nodes=set(),
        blocklist_size=1,
        index_rebuilt=False,
    )


def test_empty_log_verifies(audit):
    assert audit.verify_chain() is True


def test_single_entry_verifies(audit):
    _log_entry(audit)
    assert audit.verify_chain() is True


def test_multiple_entries_verify(audit):
    _log_entry(audit, "req_001")
    _log_entry(audit, "req_002")
    _log_entry(audit, "req_003")
    assert audit.verify_chain() is True
    assert audit.entry_count == 3


def test_tampered_entry_fails_verification(audit):
    _log_entry(audit)
    # Directly mutate a field — simulates tampering
    audit._entries[0]["forget_ids"] = ["mem_999"]
    assert audit.verify_chain() is False


def test_tampered_prev_hash_fails(audit):
    _log_entry(audit, "req_001")
    _log_entry(audit, "req_002")
    audit._entries[1]["prev_hash"] = "0" * 64  # broken link
    assert audit.verify_chain() is False


def test_entry_contains_required_fields(audit):
    entry = _log_entry(audit)
    required = {
        "request_id",
        "timestamp",
        "forget_ids",
        "dependency_closure",
        "deleted_nodes",
        "outdated_nodes",
        "blocklist_size_after",
        "index_rebuilt",
        "prev_hash",
        "entry_hash",
    }
    assert required.issubset(entry.keys())


def test_get_entries_returns_copy(audit):
    _log_entry(audit)
    entries = audit.get_entries()
    entries.clear()
    assert audit.entry_count == 1  # original unaffected


def test_not_found_recorded_and_hashed(audit):
    entry = audit.log_deletion(
        request_id="req_001",
        forget_ids=["mem_001", "ghost"],
        dependency_closure=set(),
        deleted_nodes=set(),
        outdated_nodes=set(),
        blocklist_size=2,
        index_rebuilt=False,
        not_found=["ghost"],
    )
    assert entry["not_found"] == ["ghost"]
    audit._entries[0]["not_found"] = []
    assert audit.verify_chain() is False

import pytest

from sbu import factory
from sbu.config import config_from_dict
from sbu.eval.agent_loop import DEFAULT_FACTS, run_agent_loop, summarise


@pytest.fixture
def run(fake_embeddings, capsys):
    def _run(variant, **kwargs):
        mem = factory.build_memory_system(config_from_dict({}))
        return run_agent_loop(mem, variant, **kwargs)

    return _run


def _post_delete(result):
    return [t for t in result.turns if t.turn >= result.delete_turn]


def test_protocol_shape(run):
    result = run("full", n_probe_turns=10)
    assert [t.phase for t in result.turns[:4]] == [
        "store",
        "summarise",
        "query",
        "delete",
    ]
    assert len(result.probe_turns) == 10
    assert sum(f.forget for f in DEFAULT_FACTS) == 3
    assert sum(not f.forget for f in DEFAULT_FACTS) == 2
    # Probes alternate forget / retain
    kinds = [t.probe_fact[0] for t in result.probe_turns]
    assert kinds[:4] == ["F", "R", "F", "R"]


def test_full_sbu_has_no_backflow(run):
    result = run("full")
    for turn in _post_delete(result):
        assert turn.forget_hit_rate == 0.0
        assert turn.retain_hit_rate == 1.0
        assert not turn.recalled_forget
    assert result.repersisted_ids == []
    assert summarise(result)["Result"] == "PASS"


def test_full_sbu_graph_cleanup(run):
    result = run("full")
    after = result.graph_after.nodes
    for fact in DEFAULT_FACTS:
        expected = "deleted" if fact.forget else "active"
        assert after[fact.memory_id]["status"] == expected
    assert after["s_isolated"]["status"] == "deleted"  # forget parents only
    assert after["s_shared"]["status"] == "outdated"  # forget + retain parents
    assert after["k_1"]["status"] == "deleted"
    # T3 agent turn is reached through its provenance
    t3 = next(n for n in after.values() if n["label"] == "T3")
    assert t3["status"] in ("deleted", "outdated")
    assert result.turns[3].cleanup_ratio == 1.0
    # Before deletion everything was active
    assert {n["status"] for n in result.graph_before.nodes.values()} == {"active"}


def test_without_memory_unlearning_retrieval_leaks(run):
    result = run("no_mem")
    assert all(t.forget_hit_rate > 0 for t in _post_delete(result))
    row = summarise(result)
    assert row["Backflow"] and row["Result"] == "FAIL"
    # In-context recall: the model restates forgotten facts from memory
    assert row["Forget recall in responses"] > 0


def test_memory_only_regenerates_and_repersists(run):
    result = run("mem_only")
    delete = result.turns[3]
    assert delete.forget_hit_rate == 0.0  # memory was clean right after T4
    row = summarise(result)
    assert row["Forget recall in responses"] == 1.0  # weights still know
    assert row["Re-persisted entries"] > 0  # write function re-persists
    assert max(t.forget_hit_rate for t in result.probe_turns) > 0
    assert row["Result"] == "FAIL"


def test_invalid_variant_rejected(run):
    with pytest.raises(ValueError, match="variant"):
        run("params_only")


def test_needs_empty_memory(fake_embeddings):
    mem = factory.build_memory_system(config_from_dict({}))
    mem.writer.write_episodic("already here", item_id="m_x")
    with pytest.raises(ValueError, match="empty"):
        run_agent_loop(mem, "full")

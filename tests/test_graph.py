def test_add_root_node(graph):
    graph.add_node("m_001")
    assert graph.get_children("m_001") == []


def test_add_derivation_edges(graph):
    graph.add_node("m_001")
    graph.add_derivation("m_001", "s_001")
    assert "s_001" in graph.get_children("m_001")
    assert "m_001" in graph.get_parents("s_001")
    assert graph.get_ref_count("s_001") == 1


def test_ref_count_multiple_parents(graph):
    graph.add_derivation("m_001", "s_001")
    graph.add_derivation("m_002", "s_001")
    assert graph.get_ref_count("s_001") == 2


def test_dependency_closure_single_hop(graph):
    graph.add_node("m_001")
    graph.add_derivation("m_001", "s_001")
    closure = graph.compute_dependency_closure(["m_001"])
    assert "s_001" in closure
    assert "m_001" not in closure  # forget node itself excluded from closure


def test_dependency_closure_multi_hop(graph):
    # m_001 -> s_001 -> r_001
    graph.add_derivation("m_001", "s_001")
    graph.add_derivation("s_001", "r_001")
    closure = graph.compute_dependency_closure(["m_001"])
    assert "s_001" in closure
    assert "r_001" in closure


def test_process_deletion_sole_parent(graph):
    # s_001 has only m_001 as parent → should be deleted
    graph.add_derivation("m_001", "s_001")
    to_delete, to_outdated = graph.process_deletion(["m_001"])
    assert "s_001" in to_delete
    assert "s_001" not in to_outdated


def test_process_deletion_shared_parent(graph):
    # s_001 has two parents; only one forgotten → mark outdated, not deleted
    graph.add_derivation("m_001", "s_001")
    graph.add_derivation("m_002", "s_001")
    to_delete, to_outdated = graph.process_deletion(["m_001"])
    assert "s_001" not in to_delete
    assert "s_001" in to_outdated


def test_cascade_deletion(graph):
    # m_001 -> s_001 -> r_001 (chain, sole parents)
    graph.add_derivation("m_001", "s_001")
    graph.add_derivation("s_001", "r_001")
    to_delete, _ = graph.process_deletion(["m_001"])
    assert "s_001" in to_delete
    assert "r_001" in to_delete


def test_outdated_flag(graph):
    graph.add_derivation("m_001", "s_001")
    graph.add_derivation("m_002", "s_001")
    graph.process_deletion(["m_001"])
    assert graph.is_outdated("s_001")


def test_no_self_loop(graph):
    # Nodes with no derivations produce empty closures
    graph.add_node("m_001")
    closure = graph.compute_dependency_closure(["m_001"])
    assert len(closure) == 0


def test_cascade_reaches_node_with_direct_and_derived_parent(graph):
    # r_001 depends on m_001 directly AND on s_001 (itself only from m_001).
    # Both parents go away, so r_001 must be deleted, not left "outdated"
    # with zero live parents, regardless of set iteration order.
    graph.add_derivation("m_001", "s_001")
    graph.add_derivation("m_001", "r_001")
    graph.add_derivation("s_001", "r_001")
    for i in range(5):
        graph.add_derivation("m_001", f"x_{i}")
    to_delete, to_outdated = graph.process_deletion(["m_001"])
    assert {"s_001", "r_001"} <= to_delete
    assert to_outdated == set()
    assert not graph.is_outdated("r_001")


def test_outdated_node_keeps_only_live_parents(graph):
    graph.add_derivation("m_001", "s_001")
    graph.add_derivation("m_002", "s_001")
    graph.process_deletion(["m_001"])
    assert graph.get_parents("s_001") == ["m_002"]
    assert graph.get_ref_count("s_001") == 1


def test_deleted_child_pruned_from_surviving_parent(graph):
    # Forgetting a derived node detaches it from its surviving parent
    graph.add_derivation("m_001", "s_001")
    graph.process_deletion(["s_001"])
    assert "s_001" not in graph.get_children("m_001")


def test_nodes_and_edges(graph):
    graph.add_node("m_001")
    graph.add_derivation("m_001", "s_001")
    graph.add_derivation("s_001", "r_001")
    assert graph.nodes() == {"m_001", "s_001", "r_001"}
    assert sorted(graph.edges()) == [("m_001", "s_001"), ("s_001", "r_001")]
    graph.process_deletion(["m_001"])
    assert graph.edges() == []

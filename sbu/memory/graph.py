"""
Dependency Graph — tracks which memory items were derived from which.

This is the core data structure for propagatable deletion. Every time the
write function creates a derived artifact (summary, reflection, KG node),
it registers the derivation edge here.

Structure:
  - Forward edges (children): parent_id -> [child_id, ...]
    "What was derived FROM this item?"
  - Backward edges (parents): child_id -> [parent_id, ...]
    "What sources was this item built FROM?"
  - Reference counts: derived_id -> int
    "How many live parents does this item still have?"

The dependency closure Dep(D_F) is computed by BFS from forget nodes,
following forward edges to find all reachable derived nodes.

Reference counting determines what happens to each derived node:
  - ref_count hits 0 → delete (isolated: all sources forgotten)
  - ref_count > 0   → mark outdated (shared: some sources still valid)

Paper reference: Section 3.1.1 and 3.2.1
  "Each node maintains a reference counter r(v) tracking how many nodes
   depend on it."
"""

from collections import deque


class DependencyGraph:
    def __init__(self):
        # parent_id -> list of child IDs (forward edges)
        # "summary S was derived FROM memory M" => children[M] contains S
        self._children: dict[str, list[str]] = {}

        # child_id -> list of parent IDs (backward edges)
        # "summary S was built from memories M1, M2" => parents[S] = [M1, M2]
        self._parents: dict[str, list[str]] = {}

        # derived_id -> count of live parents
        # This is len(parents[id]) initially, decremented on parent deletion
        self._ref_counts: dict[str, int] = {}

        # IDs flagged as outdated (shared artifacts with decremented refs)
        self._outdated: set[str] = set()

    def add_node(self, node_id: str) -> None:
        """
        Register a root node (raw episodic memory).
        Root nodes have no parents — they are source material.
        """
        if node_id not in self._children:
            self._children[node_id] = []

    def add_derivation(self, parent_id: str, child_id: str) -> None:
        """
        Record that child_id was derived from parent_id.

        Example: a summary (child) was generated from a raw memory (parent).
        This is called by the write function every time it creates a
        derived artifact.

        This is the provenance logging that makes dependency-aware
        deletion possible. Without this, we cannot build the graph,
        and without the graph, we cannot do propagatable deletion.
        """
        # Forward edge: parent -> child
        if parent_id not in self._children:
            self._children[parent_id] = []
        if child_id not in self._children[parent_id]:
            self._children[parent_id].append(child_id)

        # Backward edge: child -> parent
        if child_id not in self._parents:
            self._parents[child_id] = []
        if parent_id not in self._parents[child_id]:
            self._parents[child_id].append(parent_id)

        # Initialize or update ref count
        self._ref_counts[child_id] = len(self._parents[child_id])

        # Ensure child has a children entry (might be a leaf)
        if child_id not in self._children:
            self._children[child_id] = []

    def compute_dependency_closure(self, forget_ids: list[str]) -> set[str]:
        """
        Compute Dep(D_F): all derived nodes reachable from forget_ids.

        Paper equation (2):
        Dep(D_F) = {v in (S ∪ R ∪ K) | ∃m in D_F such that m ↝ v in G}

        Uses BFS from forget nodes, following forward edges.
        Returns only DERIVED nodes (not the forget nodes themselves).

        Complexity: O(|V_vis| + |E_vis|) — proportional to visited subgraph.
        """
        closure: set[str] = set()
        queue = deque(forget_ids)
        visited: set[str] = set(forget_ids)

        while queue:
            current = queue.popleft()
            for child in self._children.get(current, []):
                if child not in visited:
                    visited.add(child)
                    closure.add(child)  # this is a derived node
                    queue.append(child)  # continue traversal from here

        return closure

    def process_deletion(
        self, forget_ids: list[str], closure: set[str] | None = None
    ) -> tuple[set[str], set[str]]:
        """
        Process a deletion request through the dependency graph.

        Uses cascading deletion: when a derived node hits ref=0,
        its children also get their ref counts decremented. This
        repeats until no more zero-ref nodes are found.

        Example cascade:
          m_001 (forgotten) → s_001 (ref 2→0, deleted) → r_001 (ref 1→0, deleted)

        Args:
          forget_ids: IDs requested for deletion
          closure:    precomputed Dep(forget_ids); computed if omitted

        Returns:
          to_delete: set of derived IDs to physically delete (ref = 0)
          to_mark_outdated: set of derived IDs to flag (ref > 0)
        """
        if closure is None:
            closure = self.compute_dependency_closure(forget_ids)

        # All nodes being removed: forget set + any derived with ref→0
        removed: set[str] = set(forget_ids)
        to_delete: set[str] = set()

        # Iterate to a fixpoint. Every surviving closure node is re-evaluated
        # on each pass, because a parent may be cascade-deleted after the
        # node was first seen with live parents.
        changed = True
        while changed:
            changed = False
            for derived_id in closure - to_delete:
                parents = self._parents.get(derived_id, [])
                if not any(p not in removed for p in parents):
                    to_delete.add(derived_id)
                    removed.add(derived_id)
                    changed = True

        to_mark_outdated = closure - to_delete

        # Final ref counts for survivors
        for derived_id in to_mark_outdated:
            live = [p for p in self._parents.get(derived_id, []) if p not in removed]
            self._ref_counts[derived_id] = len(live)
            self._parents[derived_id] = live
        self._outdated.update(to_mark_outdated)

        # Clean up graph state for all removed nodes
        for rid in removed:
            # Detach from surviving parents' child lists
            for parent in self._parents.get(rid, []):
                if parent not in removed and parent in self._children:
                    self._children[parent] = [
                        c for c in self._children[parent] if c != rid
                    ]
            self._children.pop(rid, None)
            self._parents.pop(rid, None)
            self._ref_counts.pop(rid, None)
            self._outdated.discard(rid)

        return to_delete, to_mark_outdated

    def is_outdated(self, node_id: str) -> bool:
        """Check if a node has been marked outdated."""
        return node_id in self._outdated

    def get_ref_count(self, node_id: str) -> int:
        """Get current reference count for a derived node."""
        return self._ref_counts.get(node_id, 0)

    def get_parents(self, node_id: str) -> list[str]:
        """Get parent IDs of a derived node."""
        return self._parents.get(node_id, [])

    def get_children(self, node_id: str) -> list[str]:
        """Get child IDs of a node."""
        return self._children.get(node_id, [])

    def nodes(self) -> set[str]:
        """All node IDs currently in the graph."""
        return set(self._children) | set(self._parents)

    def edges(self) -> list[tuple[str, str]]:
        """All (parent, child) derivation edges currently in the graph."""
        return [
            (parent, child)
            for parent, children in self._children.items()
            for child in children
        ]

    def get_stats(self) -> dict:
        """Summary stats for debugging."""
        return {
            "total_nodes": len(self._children),
            "total_edges": sum(len(c) for c in self._children.values()),
            "derived_nodes": len(self._ref_counts),
            "outdated_nodes": len(self._outdated),
        }

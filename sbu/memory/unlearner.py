"""
Memory Unlearner — the complete memory unlearning pipeline.

This implements Algorithm 1, Step A from the paper:

  1. Block targets:     B ← B ∪ D_F
  2. Compute closure:   C ← Dep(D_F)
  3. Process refs:      decrement ref counts, decide delete vs outdated
  4. Delete:            remove D_F + zero-ref derived nodes from store
  5. Rebuild index:     if |B| > tau, rebuild vector index
  6. Audit:             append to tamper-evident log

After this pipeline completes, retrieval is clean:
  - Invariant 1: no blocked item appears in results
  - Invariant 2: derived artifacts are deleted or marked outdated

Paper reference: Section 3.2.1, Algorithm 1 Step A
"""

import uuid

from sbu.config import INDEX_REBUILD_THRESHOLD

from .audit import AuditLog
from .blocklist import Blocklist
from .graph import DependencyGraph
from .store import MemoryStore


class MemoryUnlearner:
    def __init__(
        self,
        store: MemoryStore,
        graph: DependencyGraph,
        blocklist: Blocklist,
        audit_log: AuditLog,
        index_rebuild_threshold: int = INDEX_REBUILD_THRESHOLD,
    ):
        self._store = store
        self._graph = graph
        self._blocklist = blocklist
        self._audit = audit_log
        self._rebuild_threshold = index_rebuild_threshold

    def unlearn(self, forget_ids: list[str]) -> dict:
        """
        Execute the full memory unlearning pipeline for a deletion request.

        Args:
            forget_ids: list of raw episodic memory IDs to forget

        Returns:
            dict with summary of what happened (for logging/debugging)
        """
        request_id = f"del_{uuid.uuid4().hex[:6]}"

        # IDs that are not in the store were never memorised (or were
        # already deleted). Report them rather than silently no-op.
        not_found = [fid for fid in forget_ids if self._store.get_by_id(fid) is None]

        # ─── Step 1: Block targets immediately ───────────────────
        # This is the FIRST action: instant protection.
        # From this moment, retrieval cannot return these IDs.
        self._blocklist.add_batch(forget_ids)

        # ─── Step 2: Compute dependency closure ──────────────────
        # Find all derived nodes reachable from forget_ids.
        # BFS from forget nodes, following forward edges.
        closure = self._graph.compute_dependency_closure(forget_ids)

        # ─── Step 3: Process via reference counting ──────────────
        # For each derived node in closure:
        #   ref hits 0 → add to delete set (isolated)
        #   ref > 0   → mark outdated (shared)
        to_delete, to_mark_outdated = self._graph.process_deletion(
            forget_ids, closure=closure
        )

        # Also block all derived nodes that will be deleted
        self._blocklist.add_batch(list(to_delete))

        # ─── Step 4: Physical deletion ───────────────────────────
        # Delete raw forget entries + isolated derived nodes from store
        all_to_delete = list(set(forget_ids) | to_delete)
        self._store.delete(all_to_delete)

        # Mark shared derived nodes as outdated in the store
        if to_mark_outdated:
            self._store.mark_outdated(list(to_mark_outdated))

        # ─── Step 5: Rebuild index if needed ─────────────────────
        index_rebuilt = False
        if self._blocklist.needs_index_rebuild(self._rebuild_threshold):
            self._store.rebuild_index(self._blocklist.get_pending())
            self._blocklist.mark_rebuilt()
            index_rebuilt = True

        # ─── Step 6: Audit log ───────────────────────────────────
        audit_entry = self._audit.log_deletion(
            request_id=request_id,
            forget_ids=forget_ids,
            dependency_closure=closure,
            deleted_nodes=to_delete,
            outdated_nodes=to_mark_outdated,
            blocklist_size=self._blocklist.size,
            index_rebuilt=index_rebuilt,
            not_found=not_found,
        )

        return {
            "request_id": request_id,
            "forget_ids": forget_ids,
            "not_found": not_found,
            "closure_size": len(closure),
            "deleted_derived": len(to_delete),
            "marked_outdated": len(to_mark_outdated),
            "blocklist_size": self._blocklist.size,
            "index_rebuilt": index_rebuilt,
            "audit_entry": audit_entry,
        }

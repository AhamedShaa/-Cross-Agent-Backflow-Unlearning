"""
Blocklist — a persistent hash-set of deleted memory IDs.

Why this exists:
  Physical deletion from a vector index is expensive (requires rebuild).
  The blocklist gives INSTANT protection: the moment an ID is added,
  retrieval will never return it, even before physical deletion completes.

  Two jobs:
    1. Speed of protection — immediate, O(1) per add
    2. Retrieval filter — O(1) per candidate check during search

Paper reference: Section 3.2.1
  "Target memory IDs are immediately added to a persistent blocked set B,
   enabling O(1) hash-set membership checks per candidate during retrieval."
"""


class Blocklist:
    def __init__(self):
        # The core data structure: a Python set (hash-set)
        # set lookups are O(1) average case
        self._blocked: set[str] = set()

    def add(self, memory_id: str) -> None:
        """Block a single memory ID. O(1)."""
        self._blocked.add(memory_id)

    def add_batch(self, memory_ids: list[str]) -> None:
        """Block multiple memory IDs at once."""
        self._blocked.update(memory_ids)

    def is_blocked(self, memory_id: str) -> bool:
        """Check if an ID is blocked. O(1)."""
        return memory_id in self._blocked

    def filter_candidates(self, candidate_ids: list[str]) -> list[str]:
        """
        Given a list of candidate IDs from ANN search,
        return only the ones NOT in the blocklist.

        This is the retrieval filter described in the paper:
        result(q) = first k elements of [ANN(q, k*r) minus B]
        """
        return [cid for cid in candidate_ids if cid not in self._blocked]

    @property
    def size(self) -> int:
        return len(self._blocked)

    def needs_index_rebuild(self, threshold: int) -> bool:
        """
        Check if blocklist has grown past the rebuild threshold tau.
        Paper uses tau = 100.
        When True, the vector index should be rebuilt to remove tombstones.
        """
        return len(self._blocked) > threshold

    def get_all_blocked(self) -> set[str]:
        """Return a copy of all blocked IDs (for index rebuild)."""
        return self._blocked.copy()

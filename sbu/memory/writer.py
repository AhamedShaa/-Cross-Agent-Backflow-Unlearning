"""
Write Function (w) — creates memory entries with provenance tracking.

This is the function that runs after every agent turn. It decides what
to persist and HOW to record derivation relationships.

Critical implementation requirement from the paper:
  "The write function w must record provenance on every creation.
   When a summary is generated from memory items, w must store
   which specific memory IDs produced it."

Without provenance logging, the dependency graph cannot be built,
and without the graph, propagatable deletion is impossible.

The writer handles four types of memory creation:
  1. Episodic: raw dialogue turns (no parents — these are root nodes)
  2. Semantic: summaries derived from episodic entries
  3. Reflection: higher-level insights derived from summaries or episodes
  4. KG: knowledge graph nodes extracted from any source

Each derived artifact gets registered in the dependency graph with
edges pointing from its source items.
"""

import uuid

from .graph import DependencyGraph
from .store import MemoryStore


def _generate_id(prefix: str) -> str:
    """Generate a unique ID with a type prefix. e.g., m_a1b2c3d4"""
    short_uuid = uuid.uuid4().hex[:8]
    return f"{prefix}_{short_uuid}"


class MemoryWriter:
    def __init__(self, store: MemoryStore, graph: DependencyGraph):
        self._store = store
        self._graph = graph

    def write_episodic(
        self,
        text: str,
        item_id: str | None = None,
        source_ids: list[str] | None = None,
    ) -> str:
        """
        Store an episodic memory (dialogue turn, Q&A pair, etc.)

        Raw episodic entries are ROOT nodes in the dependency graph: no
        parents. An agent turn generated from retrieved context, however,
        is derived from those memories; pass them as source_ids so that
        forgetting a source also cascades to the turns that repeated it.

        Returns the generated item ID.
        """
        if item_id is None:
            item_id = _generate_id("m")

        # Store in vector DB
        self._store.add(
            item_id=item_id,
            text=text,
            memory_type="episodic",
            source_ids=source_ids,
        )

        # Register in dependency graph
        self._graph.add_node(item_id)
        for sid in source_ids or []:
            self._graph.add_derivation(parent_id=sid, child_id=item_id)

        return item_id

    def write_semantic(
        self, text: str, source_ids: list[str], item_id: str | None = None
    ) -> str:
        """
        Store a semantic summary derived from source items.

        Args:
            text: the summary content
            source_ids: list of IDs this summary was built from
                        (the provenance — non-negotiable)

        This is where provenance logging happens:
        - The summary is stored in the vector DB with source_ids in metadata
        - Derivation edges are registered in the dependency graph
        - Reference count is initialized to len(source_ids)
        """
        if item_id is None:
            item_id = _generate_id("s")

        if not source_ids:
            raise ValueError(
                "Semantic memories MUST have source_ids. "
                "Provenance logging is non-negotiable for dependency tracking."
            )

        # Store in vector DB with provenance
        self._store.add(
            item_id=item_id,
            text=text,
            memory_type="semantic",
            source_ids=source_ids,
        )

        # Register derivation edges in graph
        # For each source → this summary
        for sid in source_ids:
            self._graph.add_derivation(parent_id=sid, child_id=item_id)

        return item_id

    def write_reflection(
        self, text: str, source_ids: list[str], item_id: str | None = None
    ) -> str:
        """
        Store a reflection derived from source items.
        Same provenance requirements as semantic memories.
        """
        if item_id is None:
            item_id = _generate_id("r")

        if not source_ids:
            raise ValueError(
                "Reflections MUST have source_ids for dependency tracking."
            )

        self._store.add(
            item_id=item_id,
            text=text,
            memory_type="reflection",
            source_ids=source_ids,
        )

        for sid in source_ids:
            self._graph.add_derivation(parent_id=sid, child_id=item_id)

        return item_id

    def write_kg_node(
        self, text: str, source_ids: list[str], item_id: str | None = None
    ) -> str:
        """
        Store a knowledge graph node derived from source items.

        The KG node's text is its textual description (gets embedded).
        The actual graph relationships (edges between entities) would
        be in a separate KG structure. For SBU's purposes, we track
        the derivation provenance here.
        """
        if item_id is None:
            item_id = _generate_id("k")

        if not source_ids:
            raise ValueError("KG nodes MUST have source_ids for dependency tracking.")

        self._store.add(
            item_id=item_id,
            text=text,
            memory_type="kg",
            source_ids=source_ids,
        )

        for sid in source_ids:
            self._graph.add_derivation(parent_id=sid, child_id=item_id)

        return item_id

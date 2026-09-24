"""
Memory Store — ChromaDB-backed vector storage for all memory types.

All memory types (episodic, semantic, reflection, KG) live in ONE
Chroma collection, distinguished by a 'type' metadata field.
This lets us search across all types in a single query while still
filtering by type when needed.

Each item stored:
  - id: unique identifier (e.g., "m_001", "s_001", "k_001")
  - document: the text content
  - metadata:
      type: "episodic" | "semantic" | "reflection" | "kg"
      source_ids: comma-separated parent IDs (provenance)
      status: "active" | "outdated"
      created_at: ISO timestamp

Paper reference: Section 4.1
  "We use OpenAI's text-embedding-ada-002 to encode memories into
   1536-dimensional vectors. The memory system stores 2000 entries."
"""

import os
from datetime import datetime, timezone

import chromadb
from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction

from config import COLLECTION_NAME, EMBEDDING_MODEL


def _get_embedding_function():
    """
    Create the embedding function.
    Uses OpenAI text-embedding-ada-002 (d=1536) to match the paper.
    Requires OPENAI_API_KEY environment variable.
    """
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise ValueError(
            "OPENAI_API_KEY not set. Export it before running:\n"
            "  export OPENAI_API_KEY='sk-...'"
        )
    return OpenAIEmbeddingFunction(
        api_key=api_key,
        model_name=EMBEDDING_MODEL,
    )


class MemoryStore:
    def __init__(self, persist_dir: str | None = None):
        """
        Initialize the memory store.

        Args:
            persist_dir: directory for persistent storage.
                         None = in-memory only (good for testing).
        """
        if persist_dir:
            self._client = chromadb.PersistentClient(path=persist_dir)
        else:
            self._client = chromadb.Client()  # in-memory

        self._embed_fn = _get_embedding_function()

        self._collection = self._client.get_or_create_collection(
            name=COLLECTION_NAME,
            embedding_function=self._embed_fn,
            metadata={"hnsw:space": "cosine"},  # cosine similarity
        )

    def add(
        self,
        item_id: str,
        text: str,
        memory_type: str,
        source_ids: list[str] | None = None,
    ) -> None:
        """
        Add a memory item to the store.

        Args:
            item_id: unique ID (e.g., "m_001")
            text: the content to store and embed
            memory_type: one of "episodic", "semantic", "reflection", "kg"
            source_ids: list of parent IDs (provenance). None for raw episodic.
        """
        metadata = {
            "type": memory_type,
            "source_ids": ",".join(source_ids) if source_ids else "",
            "status": "active",
            "created_at": datetime.now(timezone.utc).isoformat(),
        }

        self._collection.add(
            ids=[item_id],
            documents=[text],
            metadatas=[metadata],
        )

    def delete(self, item_ids: list[str]) -> None:
        """
        Physically delete items from the vector store.
        Called after blocklist + dependency processing is done.
        """
        if item_ids:
            self._collection.delete(ids=item_ids)

    def mark_outdated(self, item_ids: list[str]) -> None:
        """
        Mark items as outdated (shared artifacts with decremented refs).
        They remain in the store but are flagged.
        """
        for item_id in item_ids:
            self._collection.update(
                ids=[item_id],
                metadatas=[{"status": "outdated"}],
            )

    def query_semantic(
        self, query_text: str, n_results: int = 10
    ) -> dict:
        """
        Pure semantic (vector similarity) search.
        Returns raw Chroma results with ids, documents, distances, metadatas.
        Blocklist filtering happens in the retriever, not here.
        """
        results = self._collection.query(
            query_texts=[query_text],
            n_results=n_results,
        )
        return results

    def get_by_id(self, item_id: str) -> dict | None:
        """Fetch a single item by ID."""
        result = self._collection.get(ids=[item_id])
        if result["ids"]:
            return {
                "id": result["ids"][0],
                "document": result["documents"][0],
                "metadata": result["metadatas"][0],
            }
        return None

    def get_all_ids(self) -> list[str]:
        """Get all item IDs in the store."""
        result = self._collection.get()
        return result["ids"]

    def get_all_documents(self) -> list[dict]:
        """Get all items with their text and metadata."""
        result = self._collection.get()
        items = []
        for i in range(len(result["ids"])):
            items.append({
                "id": result["ids"][i],
                "document": result["documents"][i],
                "metadata": result["metadatas"][i],
            })
        return items

    def rebuild_index(self, blocked_ids: set[str]) -> None:
        """
        Rebuild the vector index by removing all blocked items.

        Paper reference: Section 3.2.1
          "The system periodically rebuilds the vector index when |B|
           exceeds threshold tau=100."

        Complexity: O(N * d) where N = active memories, d = 1536.
        """
        self.delete(list(blocked_ids))

    @property
    def count(self) -> int:
        return self._collection.count()

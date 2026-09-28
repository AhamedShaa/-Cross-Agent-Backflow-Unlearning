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
import uuid
from datetime import datetime, timezone

import chromadb
from chromadb.config import Settings
from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction

from sbu.config import COLLECTION_NAME, EMBEDDING_API_BASE, EMBEDDING_MODEL


def _get_embedding_function(
    model_name: str = EMBEDDING_MODEL, api_base: str = EMBEDDING_API_BASE
):
    """
    Create the embedding function.
    Uses OpenAI text-embedding-ada-002 (d=1536) routed through OpenRouter.
    Requires OPENROUTER_API_KEY environment variable.
    """
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise ValueError(
            "OPENROUTER_API_KEY not set. Add it to your .env file:\n"
            "  OPENROUTER_API_KEY=sk-or-..."
        )
    return OpenAIEmbeddingFunction(
        api_key=api_key,
        model_name=model_name,
        api_base=api_base,
    )


class MemoryStore:
    def __init__(
        self,
        persist_dir: str | None = None,
        embedding_model: str = EMBEDDING_MODEL,
        api_base: str = EMBEDDING_API_BASE,
    ):
        """
        Initialize the memory store.

        Args:
            persist_dir: directory for persistent storage.
                         None = in-memory only (good for testing).
            embedding_model: embedding model name (via OpenRouter)
            api_base: OpenAI-compatible API base URL
        """
        settings = Settings(anonymized_telemetry=False)
        if persist_dir:
            self._client = chromadb.PersistentClient(
                path=persist_dir, settings=settings
            )
            collection_name = COLLECTION_NAME
        else:
            # In-memory clients share one process-wide backend, so a fixed
            # collection name would leak state between stores (e.g. when a
            # notebook cell is re-run). Give each in-memory store its own.
            self._client = chromadb.EphemeralClient(settings=settings)
            collection_name = f"{COLLECTION_NAME}_{uuid.uuid4().hex[:8]}"

        self._embed_fn = _get_embedding_function(
            model_name=embedding_model, api_base=api_base
        )

        self._collection = self._client.get_or_create_collection(
            name=collection_name,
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

        Raises:
            ValueError: if item_id already exists. Chroma silently ignores
                duplicate adds, which would desync the store from the
                dependency graph.
        """
        if self.get_by_id(item_id) is not None:
            raise ValueError(f"Memory ID already exists: {item_id}")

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

    def query_semantic(self, query_text: str, n_results: int = 10) -> dict:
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
            items.append(
                {
                    "id": result["ids"][i],
                    "document": result["documents"][i],
                    "metadata": result["metadatas"][i],
                }
            )
        return items

    def rebuild_index(self, blocked_ids: set[str]) -> None:
        """
        Rebuild the vector index by removing the given blocked items.

        Paper reference: Section 3.2.1
          "The system periodically rebuilds the vector index when |B|
           exceeds threshold tau=100."

        Complexity: O(N * d) where N = active memories, d = 1536.
        """
        self.delete(list(blocked_ids))

    @property
    def count(self) -> int:
        return self._collection.count()

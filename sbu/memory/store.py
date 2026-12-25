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

import base64
import hashlib
import json
import os
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path

import chromadb
import numpy as np
from chromadb.api.types import Documents, EmbeddingFunction, Embeddings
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


class CachedEmbeddingFunction(EmbeddingFunction[Documents]):
    """
    An embedding function with a disk cache (docs/decisions.md, D27): each
    text's vector is computed once by `base`, keyed by the text's SHA-256,
    and appended to a jsonl file; any later call, in this or a later
    session, reads it back. Appending keeps a write per new vector cheap,
    and a line cut short by an interruption is skipped on reading.
    """

    def __init__(self, base, path: str | Path):
        self._base = base
        self.path = Path(path)
        self._vectors: dict[str, list[float]] = {}
        self.computed = 0  # texts this session sent to `base`
        if self.path.exists():
            with open(self.path, encoding="utf-8") as f:
                for line in f:
                    try:
                        entry = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    raw = base64.b64decode(entry["vector"])
                    self._vectors[entry["key"]] = np.frombuffer(
                        raw, dtype=np.float32
                    ).tolist()

    def __len__(self) -> int:
        return len(self._vectors)

    def __call__(self, input: Documents) -> Embeddings:
        keys = [hashlib.sha256(text.encode("utf-8")).hexdigest() for text in input]
        missing = {
            k: t for k, t in zip(keys, input, strict=True) if k not in self._vectors
        }
        if missing:
            vectors = self._base(list(missing.values()))
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as f:
                for key, vector in zip(missing, vectors, strict=True):
                    array = np.asarray(vector, dtype=np.float32)
                    self._vectors[key] = array.tolist()
                    encoded = base64.b64encode(array.tobytes()).decode("ascii")
                    f.write(json.dumps({"key": key, "vector": encoded}) + "\n")
            self.computed += len(missing)
        return [self._vectors[k] for k in keys]


class MemoryStore:
    def __init__(
        self,
        persist_dir: str | None = None,
        embedding_model: str = EMBEDDING_MODEL,
        api_base: str = EMBEDDING_API_BASE,
        embedding_cache_dir: str | Path | None = None,
    ):
        """
        Initialize the memory store.

        Args:
            persist_dir: directory for persistent storage.
                         None = in-memory only (good for testing).
            embedding_model: embedding model name (via OpenRouter)
            api_base: OpenAI-compatible API base URL
            embedding_cache_dir: where CachedEmbeddingFunction keeps each
                         text's vector (docs/decisions.md, D27); one file
                         per model and embedding function. None = no cache.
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
        self.embedding_cache: CachedEmbeddingFunction | None = None
        if embedding_cache_dir is not None:
            # The function's class is in the name: the no-key fallback model
            # (Chroma's default) gets its own file
            name = re.sub(r"[^\w.-]", "_", embedding_model)
            path = (
                Path(embedding_cache_dir)
                / f"{name}__{type(self._embed_fn).__name__}.jsonl"
            )
            self._embed_fn = self.embedding_cache = CachedEmbeddingFunction(
                self._embed_fn, path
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

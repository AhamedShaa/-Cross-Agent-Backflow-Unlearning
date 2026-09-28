"""
Hybrid Retriever — semantic + keyword search with blocklist enforcement.

Paper uses: 0.7 * cosine_similarity + 0.3 * BM25 keyword score.

The retrieval pipeline:
  1. Retrieve top (k * oversampling_factor) candidates via semantic search
  2. Score each candidate with BM25 keyword matching
  3. Compute hybrid score = 0.7 * semantic + 0.3 * keyword
  4. Filter out any candidate in the blocklist
  5. Filter out any candidate marked "outdated"
  6. Return top-k survivors

This enforces Invariant 1 (Blocking completeness):
  "No memory m in B appears in retrieval results."

Paper reference: Section 3.2.1
  "Memory contents are indexed via hybrid search combining symbolic
   keyword matching and dense vector retrieval, with the blocklist
   enforced at retrieval boundaries."
"""

from rank_bm25 import BM25Okapi

from sbu.config import (
    KEYWORD_WEIGHT,
    OVERSAMPLING_FACTOR,
    SEMANTIC_WEIGHT,
    TOP_K,
)

from .blocklist import Blocklist
from .store import MemoryStore


class HybridRetriever:
    def __init__(
        self,
        store: MemoryStore,
        blocklist: Blocklist,
        top_k: int = TOP_K,
        oversampling: int = OVERSAMPLING_FACTOR,
        semantic_weight: float = SEMANTIC_WEIGHT,
        keyword_weight: float = KEYWORD_WEIGHT,
    ):
        self._store = store
        self._blocklist = blocklist
        self._top_k = top_k
        self._oversampling = oversampling
        self._semantic_weight = semantic_weight
        self._keyword_weight = keyword_weight

    def retrieve(self, query: str) -> list[dict]:
        """
        Hybrid retrieval with blocklist filtering.

        Returns up to top_k items, each as:
          {"id": str, "document": str, "metadata": dict, "score": float}
        """
        # Step 1: Get more candidates than needed (oversampling)
        # This compensates for items lost to blocklist filtering
        # Capped at the store size: Chroma warns when asked for more.
        n_candidates = min(self._top_k * self._oversampling, self._store.count)
        if n_candidates == 0:
            return []

        # Semantic search via Chroma
        raw_results = self._store.query_semantic(
            query_text=query, n_results=n_candidates
        )

        if not raw_results["ids"][0]:
            return []

        # Unpack Chroma results
        candidates = []
        for i in range(len(raw_results["ids"][0])):
            cid = raw_results["ids"][0][i]
            doc = raw_results["documents"][0][i]
            meta = raw_results["metadatas"][0][i]
            # Chroma returns distances (lower = more similar for cosine)
            # Convert to similarity: similarity = 1 - distance
            distance = raw_results["distances"][0][i]
            semantic_score = 1.0 - distance

            candidates.append(
                {
                    "id": cid,
                    "document": doc,
                    "metadata": meta,
                    "semantic_score": semantic_score,
                }
            )

        # Step 2: BM25 keyword scoring
        # Tokenize all candidate documents for BM25
        tokenized_docs = [c["document"].lower().split() for c in candidates]
        if tokenized_docs:
            bm25 = BM25Okapi(tokenized_docs)
            query_tokens = query.lower().split()
            # BM25Okapi can yield negative scores on tiny corpora (terms
            # present in most documents get negative IDF); clamp to 0.
            keyword_scores = [max(0.0, float(s)) for s in bm25.get_scores(query_tokens)]

            # Normalize BM25 scores to [0, 1]
            max_kw = max(keyword_scores) if max(keyword_scores) > 0 else 1.0
            for i, c in enumerate(candidates):
                c["keyword_score"] = keyword_scores[i] / max_kw
        else:
            for c in candidates:
                c["keyword_score"] = 0.0

        # Step 3: Compute hybrid score
        for c in candidates:
            c["score"] = (
                self._semantic_weight * c["semantic_score"]
                + self._keyword_weight * c["keyword_score"]
            )

        # Step 4: Blocklist filtering — O(1) per candidate
        # This is where Invariant 1 is enforced
        filtered = [c for c in candidates if not self._blocklist.is_blocked(c["id"])]

        # Step 5: Filter outdated items
        filtered = [c for c in filtered if c["metadata"].get("status") != "outdated"]

        # Step 6: Sort by hybrid score, return top-k
        filtered.sort(key=lambda x: x["score"], reverse=True)

        results = []
        for c in filtered[: self._top_k]:
            results.append(
                {
                    "id": c["id"],
                    "document": c["document"],
                    "metadata": c["metadata"],
                    "score": c["score"],
                }
            )

        return results

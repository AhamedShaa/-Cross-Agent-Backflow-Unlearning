"""
SBU Configuration
All constants from the paper in one place.
"""

# --- Embedding ---
EMBEDDING_MODEL = "text-embedding-ada-002"
EMBEDDING_DIM = 1536

# --- Retrieval ---
TOP_K = 5                    # number of results to return
OVERSAMPLING_FACTOR = 3      # retrieve k*r candidates, filter, return k
SEMANTIC_WEIGHT = 0.7        # weight for cosine similarity in hybrid search
KEYWORD_WEIGHT = 0.3         # weight for BM25 keyword matching

# --- Memory ---
MEMORY_TYPES = ["episodic", "semantic", "reflection", "kg"]

# --- Blocklist ---
INDEX_REBUILD_THRESHOLD = 100  # tau: rebuild vector index when |B| > tau

# --- Chroma ---
COLLECTION_NAME = "sbu_memory"

import hashlib

import numpy as np
import pytest
from chromadb import Documents, EmbeddingFunction, Embeddings

import sbu.memory.store as store_module
from sbu.memory.audit import AuditLog
from sbu.memory.blocklist import Blocklist
from sbu.memory.graph import DependencyGraph


class HashingEmbeddingFunction(EmbeddingFunction[Documents]):
    """Offline, deterministic bag-of-words embedding (no API key needed)."""

    DIM = 64

    def __call__(self, input: Documents) -> Embeddings:
        vectors = []
        for text in input:
            vec = np.zeros(self.DIM, dtype=np.float32)
            for token in text.lower().split():
                digest = hashlib.md5(token.encode("utf-8")).digest()
                vec[int.from_bytes(digest[:4], "little") % self.DIM] += 1.0
            norm = np.linalg.norm(vec)
            vectors.append((vec / norm if norm else vec).tolist())
        return vectors


@pytest.fixture
def fake_embeddings(monkeypatch):
    monkeypatch.setattr(
        store_module,
        "_get_embedding_function",
        lambda *args, **kwargs: HashingEmbeddingFunction(),
    )


@pytest.fixture
def store(fake_embeddings):
    return store_module.MemoryStore(persist_dir=None)


@pytest.fixture
def blocklist():
    return Blocklist()


@pytest.fixture
def graph():
    return DependencyGraph()


@pytest.fixture
def audit():
    return AuditLog()

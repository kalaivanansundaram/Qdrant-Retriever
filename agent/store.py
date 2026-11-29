"""Qdrant collection and embeddings shared by the tools.

Qdrant runs embedded (in memory) by default, or against a server when QDRANT_URL is set.
Embeddings come from FastEmbed (all-MiniLM-L6-v2, runs locally, no API key). If that model
cannot be loaded (for example offline), a hashed character n-gram embedding keeps the agent working.
"""

from __future__ import annotations

import hashlib
import math
import os
import re
import threading
import uuid

from qdrant_client import QdrantClient, models

COLLECTION = os.getenv("QDRANT_COLLECTION", "support_tickets")
EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
FALLBACK_DIM = 512

_lock = threading.Lock()
_client: QdrantClient | None = None
_embedder = None
_embedder_name = ""
_dim = 0


def _load_embedder():
    global _embedder, _embedder_name, _dim
    if _embedder is not None or _embedder_name:
        return
    try:
        from fastembed import TextEmbedding

        model = TextEmbedding(EMBED_MODEL)
        probe = list(model.embed(["probe"]))[0]
        _embedder, _embedder_name, _dim = model, EMBED_MODEL, len(probe)
    except Exception:
        _embedder, _embedder_name, _dim = None, "hashed-ngrams", FALLBACK_DIM


def embedder_name() -> str:
    _load_embedder()
    return _embedder_name


def _hashed_vector(text: str) -> list[float]:
    vec = [0.0] * FALLBACK_DIM
    norm = re.sub(r"[^a-z0-9 ]", " ", text.lower())
    words = norm.split()
    feats = words + [f"{a} {b}" for a, b in zip(words, words[1:])]
    padded = f"  {norm}  "
    feats += [padded[i:i + 4] for i in range(len(padded) - 3)]
    for f in feats:
        h = int(hashlib.md5(f.encode()).hexdigest(), 16)
        vec[h % FALLBACK_DIM] += 1.0 if (h >> 64) & 1 else -1.0
    n = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / n for v in vec]


def embed(texts: list[str]) -> list[list[float]]:
    _load_embedder()
    if _embedder is None:
        return [_hashed_vector(t) for t in texts]
    return [list(map(float, v)) for v in _embedder.embed(texts)]


def client() -> QdrantClient:
    """Return the Qdrant client, creating the collection on first use."""
    global _client
    with _lock:
        if _client is None:
            url = os.getenv("QDRANT_URL")
            _client = QdrantClient(url=url, api_key=os.getenv("QDRANT_API_KEY")) if url else QdrantClient(":memory:")
        _load_embedder()
        name = f"{COLLECTION}_{_dim}"
        if not _client.collection_exists(name):
            _client.create_collection(
                name,
                vectors_config=models.VectorParams(size=_dim, distance=models.Distance.COSINE),
            )
        return _client


def collection_name() -> str:
    _load_embedder()
    return f"{COLLECTION}_{_dim}"


def point_id(doc_key: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, doc_key))


def doc_key(ticket_id: str, text: str) -> str:
    """Same id + same text → same point, so re-sending the open tickets never duplicates them."""
    return f"{ticket_id}::{hashlib.sha1(text.encode()).hexdigest()[:16]}"


def index_open_tickets(tickets) -> list[str]:
    """Make sure the request's open tickets are in Qdrant. Returns their doc keys.

    This only syncs the tickets the request already says are open; it is not the
    qdrant.upsert tool, which files a *new* ticket.
    """
    if not tickets:
        return []
    qc = client()
    keys = [doc_key(t.ticket_id, t.text) for t in tickets]
    existing = {
        str(p.id)
        for p in qc.retrieve(collection_name(), ids=[point_id(k) for k in keys], with_payload=False)
    }
    missing = [(k, t) for k, t in zip(keys, tickets) if point_id(k) not in existing]
    if missing:
        vectors = embed([t.text for _, t in missing])
        qc.upsert(
            collection_name(),
            points=[
                models.PointStruct(
                    id=point_id(k),
                    vector=v,
                    payload={"ticket_id": t.ticket_id, "text": t.text, "doc_key": k, "status": "open"},
                )
                for (k, t), v in zip(missing, vectors)
            ],
        )
    return keys

"""The two Qdrant tools the agent runs: qdrant.search and qdrant.upsert."""

from __future__ import annotations

from qdrant_client import models

from agent import store


def qdrant_search(text: str, open_keys: list[str], limit: int = 3, min_score: float = 0.0) -> list[dict]:
    """Search the open tickets in Qdrant for the ones closest in meaning to `text`.

    Only points whose doc_key is in `open_keys` (the tickets this request says are open)
    are considered, so tickets filed by earlier requests never leak into the answer.
    Hits below `min_score` are dropped inside Qdrant, so unrelated tickets never come back.
    Returns [{"ticket_id", "text", "score"}] best first.
    """
    if not open_keys:
        return []
    qc = store.client()
    vector = store.embed([text])[0]
    response = qc.query_points(
        collection_name=store.collection_name(),
        query=vector,
        query_filter=models.Filter(
            must=[models.FieldCondition(key="doc_key", match=models.MatchAny(any=list(open_keys)))]
        ),
        limit=max(1, min(int(limit), len(open_keys))),
        score_threshold=min_score if min_score > 0 else None,
        with_payload=True,
    )
    return [
        {
            "ticket_id": str(p.payload.get("ticket_id")),
            "text": str(p.payload.get("text")),
            "score": round(float(p.score), 4),
        }
        for p in response.points
    ]


def qdrant_upsert(text: str, ticket_id: str) -> dict:
    """File a new ticket by writing it to Qdrant. Returns {"stored": True, "ticket_id", "point_id"}."""
    qc = store.client()
    key = store.doc_key(ticket_id, text)
    pid = store.point_id(f"filed::{key}")
    qc.upsert(
        store.collection_name(),
        points=[
            models.PointStruct(
                id=pid,
                vector=store.embed([text])[0],
                payload={"ticket_id": ticket_id, "text": text, "doc_key": f"filed::{key}", "status": "new"},
            )
        ],
        wait=True,
    )
    return {"stored": True, "ticket_id": ticket_id, "point_id": pid}

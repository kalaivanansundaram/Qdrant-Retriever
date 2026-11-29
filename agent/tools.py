"""The two Qdrant tools the agent runs: qdrant.search and qdrant.upsert."""

from __future__ import annotations

from qdrant_client import models

from agent import store
from agent.text_utils import parse_open_tickets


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


def qdrant_upsert(text: str, status: str = "open") -> dict:
    """Write tickets into Qdrant. `text` holds one ticket per line as "id: text".

    The agent uses it twice: to load the request's open tickets (status "open") and to
    file a genuinely new ticket (status "new"). Points are keyed by id + text, so loading
    the same open tickets again never creates copies.
    Returns {"stored": bool, "count", "ticket_ids", "doc_keys"}.
    """
    tickets, _ = parse_open_tickets(text)
    if not tickets:
        return {"stored": False, "count": 0, "ticket_ids": [], "doc_keys": []}
    qc = store.client()
    prefix = "" if status == "open" else f"{status}::"
    keys = [prefix + store.doc_key(t.ticket_id, t.text) for t in tickets]
    vectors = store.embed([t.text for t in tickets])
    qc.upsert(
        store.collection_name(),
        points=[
            models.PointStruct(
                id=store.point_id(k),
                vector=v,
                payload={"ticket_id": t.ticket_id, "text": t.text, "doc_key": k, "status": status},
            )
            for k, t, v in zip(keys, tickets, vectors)
        ],
        wait=True,
    )
    result = {"stored": True, "count": len(tickets), "ticket_ids": [t.ticket_id for t in tickets], "doc_keys": keys}
    if status != "open":
        # Read the filed ticket back by meaning to confirm it is stored and searchable.
        check = qc.query_points(
            collection_name=store.collection_name(),
            query=vectors[0],
            query_filter=models.Filter(
                must=[models.FieldCondition(key="doc_key", match=models.MatchAny(any=keys))]
            ),
            limit=len(keys),
            with_payload=True,
        )
        found = {str(p.payload.get("doc_key")) for p in check.points}
        result["verified"] = all(k in found for k in keys)
        result["stored"] = result["verified"]
    return result

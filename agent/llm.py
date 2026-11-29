"""Gemini judge: reads the new ticket and the closest open tickets and decides duplicate or new."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

MODEL = "gemini-2.5-flash"

_llm = None


def _load_env() -> None:
    """Read GOOGLE_API_KEY (or GEMINI_API_KEY) from a .env file next to the project, if present."""
    env = Path(__file__).resolve().parent.parent / ".env"
    if env.is_file():
        for line in env.read_text().splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))
    if not os.getenv("GOOGLE_API_KEY") and os.getenv("GEMINI_API_KEY"):
        os.environ["GOOGLE_API_KEY"] = os.environ["GEMINI_API_KEY"]


def get_llm():
    global _llm
    if _llm is None:
        _load_env()
        if not os.getenv("GOOGLE_API_KEY"):
            return None
        from langchain_google_genai import ChatGoogleGenerativeAI

        kwargs = dict(model=MODEL, temperature=0, max_retries=1, timeout=30)
        try:
            _llm = ChatGoogleGenerativeAI(thinking_budget=0, **kwargs)
        except Exception:
            _llm = ChatGoogleGenerativeAI(**kwargs)
    return _llm


PROMPT = """You triage support tickets. Decide if the NEW ticket reports the same underlying problem \
as one of the OPEN tickets (a duplicate), or a different problem (new).

Tickets that mean the same thing are often worded differently: treat them as duplicates.
Do NOT call it a duplicate when only the topic overlaps but the actual problem differs \
(different feature, different file type, different platform, different symptom, or a request vs a bug).
The similarity score is from vector search (cosine, higher = closer); use it as a hint only.

NEW ticket:
{new}

Closest OPEN tickets from Qdrant:
{candidates}

Reply with JSON only, no markdown:
{{"verdict": "duplicate" or "new", "match": "<open ticket id or none>", "reason": "<one short sentence>"}}"""


def judge(new_text: str, candidates: list[dict]) -> dict | None:
    """Ask Gemini to decide. Returns {"verdict", "match", "reason"} or None if the LLM is unavailable."""
    llm = get_llm()
    if llm is None or not candidates:
        return None
    lines = "\n".join(
        f"- {c['ticket_id']} (similarity {c['score']:.2f}): {c['text']}" for c in candidates
    )
    try:
        reply = llm.invoke(PROMPT.format(new=new_text, candidates=lines))
    except Exception:
        return None
    content = reply.content if hasattr(reply, "content") else reply
    if isinstance(content, list):
        content = " ".join(
            part.get("text", "") if isinstance(part, dict) else str(part) for part in content
        )
    match = re.search(r"\{.*\}", str(content), re.S)
    if not match:
        return None
    try:
        data = json.loads(match.group())
    except json.JSONDecodeError:
        return None
    verdict = str(data.get("verdict", "")).strip().lower()
    if verdict not in {"duplicate", "new"}:
        return None
    valid_ids = {c["ticket_id"] for c in candidates}
    pick = str(data.get("match", "none")).strip()
    if verdict == "duplicate" and pick not in valid_ids:
        return None
    return {
        "verdict": verdict,
        "match": pick if verdict == "duplicate" else "none",
        "reason": str(data.get("reason", "")).strip()[:300],
    }

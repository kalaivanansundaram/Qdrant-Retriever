"""Input parsing, validation limits and personal-data redaction."""

from __future__ import annotations

import re
from dataclasses import dataclass

MAX_TICKET_CHARS = 2000      # one ticket's text is clipped to this length
MAX_OPEN_TICKETS = 500       # at most this many open tickets are indexed per request
MAX_TICKETS_CHARS = 200_000  # the docs.tickets blob is clipped to this length
MIN_TICKET_CHARS = 3         # shorter than this is not a usable ticket

_ID_LINE = re.compile(r"^\s*[-*•]?\s*([A-Za-z][\w.\-#]{0,31}|\d{1,12})\s*[:：]\s*(.+?)\s*$")

_EMAIL = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
_CARD = re.compile(r"\b(?:\d[ -]?){13,19}\b")
_PHONE = re.compile(r"(?<!\w)(?:\+?\d{1,3}[\s.\-]?)?(?:\(?\d{2,5}\)?[\s.\-]?)?\d{3,5}[\s.\-]?\d{3,5}(?!\w)")
_SSN = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_IP = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
_SECRET = re.compile(r"(?i)\b(password|passwd|pwd|api[_ -]?key|token|secret)\s*[:=]\s*\S+")


@dataclass
class OpenTicket:
    ticket_id: str
    text: str


def redact(text: str) -> str:
    """Mask personal data (emails, phone and card numbers, secrets) before it leaves the agent."""
    if not text:
        return ""
    out = _SECRET.sub(lambda m: f"{m.group(1)}: [REDACTED]", text)
    out = _EMAIL.sub("[EMAIL]", out)
    out = _SSN.sub("[ID]", out)
    out = _CARD.sub(lambda m: "[CARD]" if len(re.sub(r"\D", "", m.group())) >= 13 else m.group(), out)
    out = _IP.sub("[IP]", out)
    out = _PHONE.sub(lambda m: "[PHONE]" if len(re.sub(r"\D", "", m.group())) >= 9 else m.group(), out)
    return out


def clean_text(value) -> str:
    """Return a trimmed single-spaced string, or "" when the value is not usable text."""
    if value is None:
        return ""
    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="ignore")
    if not isinstance(value, str):
        return ""
    value = value.replace("\x00", " ")
    value = re.sub(r"\s+", " ", value).strip()
    return value[:MAX_TICKET_CHARS]


def is_meaningful(text: str) -> bool:
    """A ticket needs at least a few letters to be searchable."""
    return len(text) >= MIN_TICKET_CHARS and len(re.findall(r"[^\W\d_]", text)) >= 2


def parse_open_tickets(tickets) -> tuple[list[OpenTicket], list[str]]:
    """Parse docs.tickets ("id: text" per line). Returns tickets and warnings for skipped lines.

    Also accepts a list of such lines or a list/dict of {id, text} objects, so slightly
    different inputs do not crash the agent.
    """
    warnings: list[str] = []
    lines: list = []
    if tickets is None:
        return [], []
    if isinstance(tickets, str):
        lines = tickets[:MAX_TICKETS_CHARS].splitlines()
    elif isinstance(tickets, dict):
        lines = [f"{k}: {v}" for k, v in tickets.items()]
    elif isinstance(tickets, (list, tuple)):
        lines = list(tickets)
    else:
        return [], ["docs.tickets was not text and was ignored"]

    parsed: list[OpenTicket] = []
    seen: set[str] = set()
    skipped = 0
    for raw in lines:
        if isinstance(raw, dict):
            tid = clean_text(str(raw.get("id") or raw.get("ticket_id") or ""))
            body = clean_text(raw.get("text") or raw.get("body") or "")
        else:
            m = _ID_LINE.match(str(raw or ""))
            if not m:
                if str(raw or "").strip():
                    skipped += 1
                continue
            tid, body = m.group(1).strip(), clean_text(m.group(2))
        if not tid or not is_meaningful(body) or tid in seen:
            skipped += 1
            continue
        seen.add(tid)
        parsed.append(OpenTicket(tid, body))
        if len(parsed) >= MAX_OPEN_TICKETS:
            warnings.append(f"only the first {MAX_OPEN_TICKETS} open tickets were used")
            break
    if skipped:
        warnings.append(f"{skipped} open-ticket line(s) were not in 'id: text' form and were skipped")
    return parsed, warnings


def next_ticket_id(open_ids: list[str]) -> str:
    """Pick an id for a new ticket that does not clash with the open ones (t1, t2 → t3)."""
    nums = [int(m.group(1)) for i in open_ids if (m := re.fullmatch(r"[A-Za-z]*(\d+)", i))]
    prefix = "t"
    for i in open_ids:
        m = re.fullmatch(r"([A-Za-z]+)\d+", i)
        if m:
            prefix = m.group(1)
            break
    n = (max(nums) + 1) if nums else len(open_ids) + 1
    candidate = f"{prefix}{n}"
    while candidate in open_ids:
        n += 1
        candidate = f"{prefix}{n}"
    return candidate

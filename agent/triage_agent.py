"""Ticket triage agent.

Flow for every request:
  1. Validate the new ticket text and parse the open tickets ("id: text" per line).
  2. qdrant.upsert: load the open tickets into Qdrant (keyed by id + text so re-sends are idempotent).
  3. qdrant.search: find the open tickets closest in meaning to the new one.
  4. Decide: Gemini reads the new ticket and the top matches and says duplicate/new;
     a cosine-score threshold decides when the LLM is unavailable.
  5. Duplicate → link to the open ticket, store nothing.
     New → qdrant.upsert writes the ticket into Qdrant with a fresh id.
Every reply has the same fields, including on errors, and lists the tools that ran.
"""

from __future__ import annotations

import os
import time

from agent import llm, store, tools
from agent.text_utils import clean_text, is_meaningful, next_ticket_id, parse_open_tickets, redact

# Cosine thresholds. MiniLM puts reworded duplicates around 0.6-0.9 and different issues below ~0.5.
DUP_THRESHOLD = float(os.getenv("DUP_THRESHOLD", "0.62"))
FALLBACK_DUP_THRESHOLD = 0.45   # for the offline hashed-ngram embedding
NEAR_EXACT = 0.95               # practically the same text: duplicate without asking the LLM
NO_MATCH_FLOOR = 0.20           # below this nothing is close enough to be a duplicate
RELEVANCE_FLOOR = float(os.getenv("RELEVANCE_FLOOR", "0.40"))  # search drops hits below this
FALLBACK_RELEVANCE_FLOOR = 0.15
TOP_K = 3
OPEN_STATUS, NEW_STATUS = "open", "new"
TOOL_ATTEMPTS = 2               # one retry for a tool that errors or times out


class TicketTriageAgent:
    def __init__(self) -> None:
        self.top_k = TOP_K
        self.attempts = TOOL_ATTEMPTS
        self.min_score = RELEVANCE_FLOOR
        self.open_status = OPEN_STATUS
        self.new_status = NEW_STATUS
        self.trajectory: list[dict] = []
        self.last_tool_error = ""

    # ------------------------------------------------------------------ helpers
    def _trace(self, capability: str, status: str, started: float, detail: str = "") -> None:
        step = {"name": capability, "status": status, "ms": int((time.perf_counter() - started) * 1000)}
        if detail:
            step["detail"] = detail[:200]
        self.trajectory.append(step)

    def _reply(self, status: str, answer: str, verdict: str = "", match: str = "", stored: str = "", **extra) -> dict:
        reply = {
            "status": status,
            "answer": redact(answer),
            "verdict": verdict,
            "match": match,
            "stored": stored,
            "trajectory": list(self.trajectory),
        }
        reply.update(extra)
        return reply

    def _upsert(self, text: str, status: str):
        """Run qdrant.upsert with one retry. Returns the tool result, or None if it kept failing."""
        self.last_tool_error = ""
        for attempt in range(self.attempts):
            started = time.perf_counter()
            try:
                result = tools.qdrant_upsert(text=text, status=status)
                self._trace("qdrant.upsert", "ok", started, f"{result.get('count', 0)} {status} ticket(s) written")
                return result
            except Exception as exc:
                self.last_tool_error = type(exc).__name__
                self._trace("qdrant.upsert", "error", started, f"{self.last_tool_error}: {exc}")
        return None

    def _error(self, answer: str, **extra) -> dict:
        return self._reply("error", answer, "", "", "", **extra)

    # ------------------------------------------------------------------ entry
    def run(self, tickets=None, text=None) -> dict:
        self.trajectory = []
        try:
            return self._triage(tickets, text)
        except Exception as exc:  # never crash the caller; always return every field
            return self._error(f"Triage failed unexpectedly ({type(exc).__name__}); nothing was stored.")

    def _triage(self, tickets, text) -> dict:
        text = clean_text(text)
        if not text:
            return self._error("No new ticket text was given, so there is nothing to triage. Nothing was stored.")
        if not is_meaningful(text):
            return self._error("The new ticket text is too short or has no words to match on. Nothing was stored.")

        open_tickets, warnings = parse_open_tickets(tickets)
        open_ids = [t.ticket_id for t in open_tickets]
        # ---- qdrant.upsert #1: load this request's open tickets into Qdrant
        keys = [store.doc_key(t.ticket_id, t.text) for t in open_tickets]
        if open_tickets:
            loaded = self._upsert("\n".join(f"{t.ticket_id}: {t.text}" for t in open_tickets), self.open_status)
            if loaded is None:
                warnings.append("loading the open tickets into Qdrant failed; searched what was already stored")
        if store.embedder_name() == "hashed-ngrams":
            self.min_score = FALLBACK_RELEVANCE_FLOOR

        # ---- qdrant.search (always run for a valid new ticket)
        matches, search_error = None, ""
        for attempt in range(self.attempts):
            started = time.perf_counter()
            try:
                matches = tools.qdrant_search(text=text, open_keys=keys, limit=self.top_k, min_score=self.min_score)
                self._trace("qdrant.search", "ok", started, f"{len(matches)} match(es)")
                break
            except Exception as exc:
                search_error = type(exc).__name__
                self._trace("qdrant.search", "error", started, f"{search_error}: {exc}")
        if matches is None:
            return self._error(
                f"The Qdrant search tool failed ({search_error}) after {self.attempts} attempts, so the ticket "
                "could not be checked for duplicates. It was not stored; please retry.",
                warnings=warnings,
            )

        # ---- decide
        decision = self._decide(text, matches)
        best = matches[0] if matches else None
        common = {
            "candidates": [{**m, "text": redact(m["text"])} for m in matches],
            "similarity": best["score"] if best else 0.0,
            "decided_by": decision["decided_by"],
            "open_tickets_checked": len(open_ids),
            "embedding_model": store.embedder_name(),
            "warnings": warnings,
        }

        if decision["verdict"] == "duplicate":
            hit = next(m for m in matches if m["ticket_id"] == decision["match"])
            answer = (
                f"Duplicate of {hit['ticket_id']}: \"{hit['text']}\" describes the same problem "
                f"(similarity {hit['score']:.2f}), so it is linked to {hit['ticket_id']} instead of being filed again."
            )
            if decision.get("reason"):
                answer += f" Reason: {decision['reason']}"
            return self._reply("ok", answer, "duplicate", hit["ticket_id"], "no", **common)

        # ---- new → qdrant.upsert #2: file the new ticket
        new_id = next_ticket_id(open_ids)
        safe_text = redact(text)
        result = self._upsert(f"{new_id}: {safe_text}", self.new_status)
        upsert_error = self.last_tool_error

        closest = (
            f"The closest open ticket was {best['ticket_id']} (\"{best['text']}\", similarity {best['score']:.2f}), "
            "which is a different problem."
            if best else "No open ticket is similar to it."
        )
        if decision.get("reason") and best:
            closest += f" Reason: {decision['reason']}"
        if not result or not result.get("stored"):
            return self._reply(
                "error",
                f"New ticket: no open ticket matches it. {closest} Filing it failed because the Qdrant "
                f"upsert tool failed ({upsert_error}) after {self.attempts} attempts, so it was NOT stored; please retry.",
                "new", "none", "no", **common,
            )
        return self._reply(
            "ok",
            f"New ticket: no open ticket describes the same problem. {closest} Filed it as {new_id} and confirmed it is searchable in Qdrant.",
            "new", "none", "yes", new_ticket_id=new_id, **common,
        )

    def _decide(self, text: str, matches: list[dict]) -> dict:
        if not matches:
            return {"verdict": "new", "match": "none", "decided_by": "no-close-match"}
        best = matches[0]
        if best["score"] >= NEAR_EXACT:
            return {"verdict": "duplicate", "match": best["ticket_id"], "decided_by": "near-exact-score"}
        if best["score"] < NO_MATCH_FLOOR:
            return {"verdict": "new", "match": "none", "decided_by": "low-score"}

        judged = llm.judge(text, matches)
        if judged:
            return {**judged, "decided_by": f"llm:{llm.MODEL}"}

        threshold = DUP_THRESHOLD if store.embedder_name() != "hashed-ngrams" else FALLBACK_DUP_THRESHOLD
        if best["score"] >= threshold:
            return {"verdict": "duplicate", "match": best["ticket_id"], "decided_by": f"score>={threshold}"}
        return {"verdict": "new", "match": "none", "decided_by": f"score<{threshold}"}

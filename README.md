# Qdrant Ticket Triage Agent

An agent that checks a new support ticket against the open tickets in **Qdrant**, links duplicates, and files genuinely new tickets by writing them to Qdrant itself.

## How it works

```
new ticket + open tickets
        │
        ▼
 validate & parse ("id: text" per line, limits, PII redaction)
        │
        ▼
 sync open tickets → Qdrant (embedded, FastEmbed all-MiniLM-L6-v2, cosine)
        │
        ▼
 qdrant.search  ── top 3 open tickets closest in meaning
        │
        ▼
 decide: Gemini 2.5 Flash judges duplicate vs new from the top matches
         (score guards: ≥0.95 duplicate, <0.20 new; threshold 0.62 if the LLM is unavailable)
        │
   ┌────┴─────────────┐
duplicate            new
match = open id      qdrant.upsert → stored with a fresh id (t6, …)
stored = no          stored = yes
```

Every reply has `status`, `answer`, `verdict`, `match`, `stored` and `trajectory` (the tools that actually ran, with status and timing), including error replies.

## Reliability

- **Bad input**: empty / whitespace / non-text ticket → `status: error`, empty fields, nothing stored. Malformed open-ticket lines are skipped and reported in `warnings`.
- **Failing tools**: each Qdrant tool gets one retry; if it still fails or times out the agent returns `status: error` and says nothing was stored.
- **Isolation**: searches are filtered to the open tickets of the current request, so tickets filed earlier never leak into a match.
- **Personal data**: emails, phone/card numbers, IPs and secrets are masked in answers and in what is stored.
- **Limits**: ticket text clipped to 2,000 chars, at most 500 open tickets per request.
- **Offline**: if the embedding model cannot be downloaded, a hashed n-gram embedding keeps the agent running.

## Layout

| File | Purpose |
|---|---|
| `agent/triage_agent.py` | `TicketTriageAgent.run(tickets, text)` – the entry point |
| `agent/tools.py` | `qdrant_search`, `qdrant_upsert` – the two tools |
| `agent/store.py` | Qdrant client, collection, embeddings, open-ticket sync |
| `agent/llm.py` | Gemini judge (`langchain_google_genai`) |
| `agent/text_utils.py` | parsing, validation limits, PII redaction |
| `agent_config.yaml` | HiDevs eval config |
| `tests/smoke_test.py` | local run through the eval harness |

## Run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # add your GOOGLE_API_KEY (Gemini)
python tests/smoke_test.py    # local check
hidevs-eval login --code <TEAM_CODE>
hidevs-eval eval --config agent_config.yaml
```

Optional env: `QDRANT_URL` / `QDRANT_API_KEY` to use a Qdrant server instead of the embedded store, `DUP_THRESHOLD` to tune the fallback threshold.

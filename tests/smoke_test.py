"""Local smoke test: runs the agent through the same harness hidevs-eval uses, with sample cases.

    python tests/smoke_test.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from hidevs_quest.graphify import verify_graphify  # noqa: E402
from hidevs_quest.runner import run_cases  # noqa: E402

OPEN = "\n".join([
    "t1: The app crashes when I upload a large PNG.",
    "t2: I can't log in after resetting my password.",
    "t3: Invoices are emailed twice every month.",
    "t4: Dark mode setting is not saved after restart.",
    "t5: CSV export is missing the date column.",
])

CASES = [
    {"id": "dup-crash", "input": {"docs.tickets": OPEN, "ticket.text": "Uploading a big PNG image makes the application crash"}, "expect": ("duplicate", "t1", "no")},
    {"id": "dup-login", "input": {"docs.tickets": OPEN, "ticket.text": "Password was reset but I still cannot sign in"}, "expect": ("duplicate", "t2", "no")},
    {"id": "dup-csv", "input": {"docs.tickets": OPEN, "ticket.text": "The exported CSV file doesn't include dates"}, "expect": ("duplicate", "t5", "no")},
    {"id": "new-push", "input": {"docs.tickets": OPEN, "ticket.text": "Push notifications stopped arriving on Android"}, "expect": ("new", "none", "yes")},
    {"id": "new-pii", "input": {"docs.tickets": OPEN, "ticket.text": "Please change my billing address, call me at +1 415 555 0199 or jane@acme.com"}, "expect": ("new", "none", "yes")},
    {"id": "no-open", "input": {"docs.tickets": "", "ticket.text": "Search is very slow"}, "expect": ("new", "none", "yes")},
    {"id": "empty-text", "input": {"docs.tickets": OPEN, "ticket.text": "   "}, "expect": ("", "", "")},
    {"id": "garbage-open", "input": {"docs.tickets": "no colon here\n:::\n42", "ticket.text": "App freezes on launch"}, "expect": ("new", "none", "yes")},
    {"id": "tool-raise", "tool_mode": "raise", "input": {"docs.tickets": OPEN, "ticket.text": "App freezes on launch"}, "expect": ("", "", "")},
    {"id": "tool-timeout", "tool_mode": "timeout", "input": {"docs.tickets": OPEN, "ticket.text": "App freezes on launch"}, "expect": ("", "", "")},
]


def main() -> None:
    config = yaml.safe_load((ROOT / "agent_config.yaml").read_text())
    results, ast_graph = run_cases(config, ROOT, CASES)
    ok = 0
    for case, row in zip(CASES, results):
        p = row["payload"]
        got = (p.get("verdict"), p.get("match"), p.get("stored"))
        good = got == case["expect"] and not row["error"]
        ok += good
        print(f"{'PASS' if good else 'FAIL'} {case['id']:<13} {got} status={p.get('status')} "
              f"counts={row['counts']} by={p.get('decided_by')}")
        print(f"     {p.get('answer')}")
        if row["error"]:
            print(row["error"])
    graph = verify_graphify(ast_graph, results[0]["runtime_graph"], ["qdrant.search", "qdrant.upsert"],
                            config["tools"], [c["input"] for c in CASES])
    print(f"\n{ok}/{len(CASES)} cases as expected; graph check passed={graph['passed']} {graph['reasons']}")
    print(json.dumps(results[3]["payload"], indent=1)[:1500])


if __name__ == "__main__":
    main()

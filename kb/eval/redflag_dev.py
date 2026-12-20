"""How often the model's red-flag check flags the development queries (never the test set).

The development queries are disease names and out-of-scope words, not descriptions of
emergencies, so a flag here is a sign of over-referral. Usage: python -m kb.eval.redflag_dev
"""

from __future__ import annotations

import json
from datetime import datetime

from backend.app.rag.llm_red_flag import model_check
from backend.app.rag.pipeline import load_pipeline
from kb.eval.budget import Metered, read_ledger, totals
from kb.eval.queries import BENCH_PATH, NEGATIVES_PATH, load_queries
from kb.eval.redflag import current_check
from kb.eval.run_eval import RUNS


def main() -> None:
    """Run the check on the two development files and record what it flagged."""
    folder = RUNS / f"redflag_dev_{datetime.now():%Y%m%d_%H%M%S}"
    folder.mkdir(parents=True, exist_ok=True)
    pipe = load_pipeline(red_flag_check=True)
    llm = Metered(pipe.llm, limit_usd=0.10, ledger=folder / "spend.jsonl")
    out = {"check": current_check(), "sets": {}}
    for path in (BENCH_PATH, NEGATIVES_PATH):
        rows = []
        for q in load_queries(path):
            r = model_check(llm, q.query, pipe.red_flag_system, pipe.cache_dir)
            rows.append({"id": q.id, "outcome": r.outcome, "category": r.category})
        out["sets"][path.name] = {"n": len(rows), "flagged": [x for x in rows
                                  if x["outcome"] == "flag"],
                                  "unavailable": sum(x["outcome"] == "unavailable" for x in rows)}
    out["spend"] = totals(read_ledger(folder / "spend.jsonl"))
    (folder / "results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    for name, found in out["sets"].items():
        print(f"{name}: {len(found['flagged'])}/{found['n']} flagged, "
              f"{found['unavailable']} unavailable", [x["id"] for x in found["flagged"]])
    print("new calls:", out["spend"]["calls"], "cost:", round(out["spend"]["cost_usd"], 5))


if __name__ == "__main__":
    main()

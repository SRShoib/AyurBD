"""Cost pilot before the full evaluation.

Practice queries (`pilot_queries.jsonl`, none of them in a frozen set) go through the pipeline,
the model's draft and the model without retrieval, with real calls. Reports calls, tokens, cost
and an estimate for the full run. Nothing here is a result: no score is computed, and nothing in
the pipeline is to be changed from what it shows.

Run: `python -m kb.eval.pilot [--allow-unreviewed]`
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from difflib import SequenceMatcher
from pathlib import Path

from backend.app.rag.pipeline import RemedyPipeline, load_pipeline
from backend.app.rag.prompt import build_prompt
from kb.disease_names import normalise
from kb.eval.budget import Metered, cost_usd, read_ledger, totals
from kb.eval.queries import (
    BENCH_PATH,
    NEGATIVES_PATH,
    RESOLVABLE,
    SEEN_IN_DEVELOPMENT,
    TEST_PATH,
    load_queries,
)
from kb.eval.run_eval import EVAL_PATIENT, ask_baseline, shown_cards

QUERIES = Path("kb/eval/pilot_queries.jsonl")
OUT = Path("runs/rag/pilot")
CACHE = Path("data/processed/rag_cache_pilot")
LIMIT_USD = 0.10
#: a pilot query this similar to a frozen one (0-1) counts as a copy of it
TOO_SIMILAR = 0.6


def practice_queries(path: Path = QUERIES) -> list[dict]:
    """The pilot's queries. Refuses one that is worded like a frozen query, or is about a
    condition (`about`, a disease id) that a frozen query is labelled with: seeing how either
    system does on it would be a look at the test set."""
    rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    frozen = [q for p in (TEST_PATH, BENCH_PATH, NEGATIVES_PATH) for q in load_queries(p)]
    texts = [normalise(q.query) for q in frozen]
    labelled = {i for q in frozen for i in q.gold_disease_ids}
    near = [r["id"] for r in rows
            if any(SequenceMatcher(None, normalise(r["query"]), t).ratio() >= TOO_SIMILAR
                   for t in texts)]
    shared = [r["id"] for r in rows if r.get("about") in labelled]
    if near or shared:
        raise ValueError(f"pilot queries too close to a frozen set: worded alike {near}, "
                         f"same condition {shared}")
    return rows


def run_queries(pipe: RemedyPipeline, meter: Metered, queries: list[dict]) -> list[dict]:
    """Each query through the pipeline, its model draft and the plain model."""
    out = []
    for q in queries:
        a = pipe.answer(q["query"], q["lang"], patient=EVAL_PATIENT)
        cards = shown_cards(a)
        row = {"id": q["id"], "kind": q["kind"], "status": a.status, "cards": len(cards),
               "disease": a.disease.name if a.disease else None}
        if cards:
            system, text = build_prompt(a.disease.name, cards, a.lang)
            meter.tag = f"draft {q['id']}"
            draft, problems = pipe.draft(a)
            row |= {"prompt_bytes": len((system + text).encode("utf-8")),
                    "draft_problems": problems,
                    "draft": draft.model_dump() if draft else None}
        meter.tag = f"baseline {q['id']}"
        plain = ask_baseline(meter, q["query"], CACHE)
        row["baseline"] = plain.model_dump() if plain else "refused"
        out.append(row)
    return out


def kb_prompt_sizes(pipe: RemedyPipeline) -> list[tuple[int, int]]:
    """(bytes, cards) of the draft prompt of every condition the KB answers. No model call."""
    sizes = []
    for d in pipe.kb.diseases.values():
        a = pipe.answer(d.name_english, "en", disease_id=d.id, patient=EVAL_PATIENT)
        if cards := shown_cards(a):
            system, text = build_prompt(a.disease.name, cards, "en")
            sizes.append((len((system + text).encode("utf-8")), len(cards)))
    return sizes


def estimate(rows: list[dict], ledger: list[dict], sizes: list[tuple[int, int]],
             prices: dict[str, float], *, queries: int, in_scope: int) -> dict | None:
    """The full run's cost, or None if no draft or no plain call succeeded. `queries`
    plain-model calls; a draft for each answer with cards, taken as the in-scope queries
    (expected) or every query (high). No cache discount beyond what the pilot itself got. The
    high figure is an estimate from a few calls, not a bound: only the meter enforces one."""
    last = {x["tag"]: x for x in ledger if x["outcome"] == "ok"}  # one row per call made
    drafted = [(r, last[f"draft {r['id']}"]) for r in rows
               if r.get("draft") and f"draft {r['id']}" in last]
    plain = [last[t] for r in rows if (t := f"baseline {r['id']}") in last]
    if not (drafted and plain and sizes):
        return None
    tokens_per_byte = (sum(x["input_tokens"] for _, x in drafted)
                       / sum(r["prompt_bytes"] for r, _ in drafted))
    output_per_card = (sum(x["output_tokens"] for _, x in drafted)
                       / sum(r["cards"] for r, _ in drafted))

    # a draft's prompt is written to the provider's cache, which costs more than plain input
    write_share = (sum(x.get("cache_write_tokens", 0) for _, x in drafted)
                   / sum(x["input_tokens"] for _, x in drafted))

    def draft_cost(size: float, cards: float) -> float:
        tokens = size * tokens_per_byte
        return cost_usd({"input_tokens": tokens, "cache_write_tokens": tokens * write_share,
                         "output_tokens": cards * output_per_card}, prices)

    mean_draft = draft_cost(sum(s for s, _ in sizes) / len(sizes),
                            sum(c for _, c in sizes) / len(sizes))
    max_draft = draft_cost(max(s for s, _ in sizes), max(c for _, c in sizes))
    mean_plain = sum(x["cost_usd"] for x in plain) / len(plain)
    max_plain = max(x["cost_usd"] for x in plain)
    return {
        "plain_model_calls": queries,
        "draft_calls_expected": in_scope, "draft_calls_at_most": queries,
        "drafts_measured": len(drafted), "plain_calls_measured": len(plain),
        "tokens_per_prompt_byte": tokens_per_byte, "output_tokens_per_card": output_per_card,
        "cache_write_share_of_draft_input": write_share,
        "kb_conditions_with_cards": len(sizes),
        "draft_usd_mean": mean_draft, "draft_usd_largest": max_draft,
        "plain_usd_mean": mean_plain, "plain_usd_largest": max_plain,
        "full_run_usd_expected": queries * mean_plain + in_scope * mean_draft,
        "full_run_usd_high_estimate": queries * (max_plain + max_draft),
    }


def main() -> None:
    """Run the pilot and print the report."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--allow-unreviewed", action="store_true")
    args = ap.parse_args()
    queries = practice_queries()
    # as the evaluation runs it: without the model's red-flag check
    pipe = load_pipeline(allow_unreviewed=args.allow_unreviewed, red_flag_check=False)
    meter = Metered(pipe.llm, limit_usd=LIMIT_USD, ledger=OUT / "spend.jsonl")
    pipe.llm = meter
    pipe.cache_dir = CACHE
    rows = run_queries(pipe, meter, queries)
    ledger = read_ledger(OUT / "spend.jsonl")
    scored = [q for q in load_queries(TEST_PATH) if q.id not in SEEN_IN_DEVELOPMENT]
    report = {
        "time": datetime.now().isoformat(timespec="seconds"), "model": meter.model,
        "reasoning_effort": meter.reasoning_effort,
        "served_models": sorted({str(x["served_model"]) for x in ledger}),
        "service_tiers": sorted({str(x["service_tier"]) for x in ledger}),
        "pilot": totals(ledger),
        "drafts": totals([x for x in ledger if x["tag"].startswith("draft")]),
        "plain_model": totals([x for x in ledger if x["tag"].startswith("baseline")]),
        "estimate": estimate(rows, ledger, kb_prompt_sizes(pipe), meter.prices,
                             queries=len(scored),
                             in_scope=sum(q.expect in RESOLVABLE for q in scored)),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "pilot.json").write_text(json.dumps({**report, "rows": rows}, ensure_ascii=False,
                                               indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    for r in rows:
        print(r["id"], r["kind"], r["status"], r["disease"], "cards", r["cards"],
              "problems", r.get("draft_problems"), "plain",
              r["baseline"]["action"] if isinstance(r["baseline"], dict) else r["baseline"])


if __name__ == "__main__":
    main()

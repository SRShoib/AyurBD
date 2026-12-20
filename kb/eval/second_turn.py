"""Second-turn faithfulness: the user picks the right "did you mean" option, and the model's draft
of that answer is checked against its records.

Added after the results of a full run were seen (2026-12-20). It changes no threshold and no
earlier figure: it replays that run's queries that were offered a list holding the right
condition, with the model's red-flag check off as in that run. The pick is made with the gold
label, so the figures say how faithful the answer is once the right condition is chosen, not how
often a user chooses it.

Usage: python -m kb.eval.second_turn --run runs/rag/eval_<date> [--max-usd 1]
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from datetime import datetime
from pathlib import Path

from backend.app.rag.pipeline import DEFAULT_CACHE, RemedyPipeline, load_pipeline
from backend.app.rag.prompt import PROMPT_VERSION, build_prompt
from kb.eval.budget import Metered, read_ledger, totals
from kb.eval.metrics import share, wilson
from kb.eval.queries import TEST_PATH, Query, assert_frozen, load_queries
from kb.eval.run_eval import (
    EVAL_PATIENT,
    LEDGER,
    PIPELINE_FILES,
    RUNS,
    SPEND_LIMIT_USD,
    TABLES,
    draft_claims,
    file_hashes,
    shown_cards,
    shows_dose,
)

SELECTED = "asked_with_right_option"
COUNTED = ("drafts", "drafts_rejected", "drafts_fully_supported", "claims", "supported",
           "name_total", "name_supported", "dose_total", "dose_supported", "failed_calls")


def second_turn_row(pipe: RemedyPipeline, q: Query) -> tuple[dict, Counter]:
    """Ask, pick the first offered condition that is right, ask again and check the draft."""
    lang = "bn" if q.lang == "bn" else "en"
    first = pipe.answer(q.query, lang, patient=EVAL_PATIENT)
    gold = set(q.gold_disease_ids)
    picked = next((o.disease_id for o in first.options if o.disease_id in gold), None)
    if first.status != "did_you_mean" or picked is None:
        raise RuntimeError(f"{q.id}: no longer offered the right condition; the pipeline differs "
                           "from the run being replayed")
    answer = pipe.answer(q.query, lang, disease_id=picked, patient=EVAL_PATIENT)
    cards = shown_cards(answer)
    row = {"id": q.id, "kind": q.kind, "lang": q.lang, "picked": picked, "status": answer.status,
           "cards": len(cards), "dose_shown": shows_dose(answer)}
    counts: Counter = Counter()
    if cards:
        # one cached draft answers every query with this prompt: it is counted once
        system, text = build_prompt(answer.disease.name, cards, lang)
        row["prompt_sha"] = hashlib.sha256((system + text).encode("utf-8")).hexdigest()[:16]
        draft, problems = pipe.draft(answer)
        row |= {"draft_accepted": draft is not None and not problems, "draft_problems": problems,
                "model_text": draft.model_dump() if draft else None}
        if draft is None:
            counts["failed_calls"] += 1
        else:
            claims = draft_claims(draft, cards)
            counts += claims
            total = claims["name_total"] + claims["dose_total"]
            supported = claims["name_supported"] + claims["dose_supported"]
            counts["claims"], counts["supported"] = total, supported
            counts["drafts"] += 1
            counts["drafts_rejected"] += bool(problems)
            counts["drafts_fully_supported"] += total > 0 and supported == total
    return row, counts


def first_of_each(rows: list[dict]) -> list[str]:
    """The post-check's problems, each distinct prompt once."""
    seen = {r.get("prompt_sha", r.get("id")): r.get("draft_problems") or [] for r in rows}
    return [p for problems in seen.values() for p in problems]


def summarise(rows: list[dict], counts: Counter) -> dict:
    """The second turn's outcomes and claim counts."""
    return {"queries": len(rows),
            "folk_use_only": sum(r["status"] == "answer" and not r["cards"] for r in rows),
            "outcomes": dict(Counter(r["status"] for r in rows)),
            "with_cards": sum(r["cards"] > 0 for r in rows),
            "with_dose": sum(r["dose_shown"] for r in rows),
            **{k: counts[k] for k in COUNTED},
            "rate": share(counts["supported"], counts["claims"]),
            "names": share(counts["name_supported"], counts["name_total"]),
            "doses": share(counts["dose_supported"], counts["dose_total"]),
            "reject_reasons": dict(Counter(p.split(":")[0] for p in first_of_each(rows)))}


def _share(hits: int, total: int, *, interval: bool = False) -> str:
    if not total:
        return "-"
    text = f"{hits}/{total} = {hits / total:.3f}"
    if interval:
        low, high = wilson(hits, total)
        text += f" [{low:.3f}, {high:.3f}]"
    return text


def table(out: dict, meta: dict) -> str:
    """The Markdown table."""
    rows = [("queries replayed (offered the right condition)", str(out["queries"])),
            ("answered with folk uses only (nothing to draft)", str(out["folk_use_only"])),
            ("answered with preparations after the pick", str(out["with_cards"])),
            ("... of which show a dose", str(out["with_dose"])),
            ("told to see a doctor after the pick", str(out["outcomes"].get("red_flag", 0))),
            ("no preparation to show", str(out["outcomes"].get("no_records", 0))),
            ("distinct model drafts", str(out["drafts"])),
            ("model calls that failed", str(out["failed_calls"])),
            ("drafts with every copied name and dose supported",
             _share(out["drafts_fully_supported"], out["drafts"], interval=True)),
            ("copied names and doses supported", _share(out["supported"], out["claims"])),
            ("... names", _share(out["name_supported"], out["name_total"])),
            ("... doses with their source and page",
             _share(out["dose_supported"], out["dose_total"])),
            ("drafts rejected by the post-check",
             _share(out["drafts_rejected"], out["drafts"]))]
    lines = ["# Phase 4: second-turn faithfulness", "",
             f"Run `{meta['run']}`, replaying `{meta['replays']}`; LLM {meta['llm']}. This measure "
             "was added after that run's results were seen (2026-12-20). The right condition is "
             "picked with the gold label, so it says nothing about how often a user picks it. "
             "Queries that lead to the same prompt share one draft, counted once. Only copied "
             "names, doses and their sources are counted, not the free text of a draft. Claims "
             "within one draft are not independent, so no interval is given for them. The drafts "
             "are not shown to users.", "",
             "| measure | value |", "|---|---|",
             *[f"| {name} | {value} |" for name, value in rows]]
    return "\n".join(lines) + "\n"


def main() -> None:
    """Replay a finished run's "did you mean" queries with the right option picked."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", type=Path, required=True, help="folder holding results.json")
    ap.add_argument("--max-usd", type=float, default=SPEND_LIMIT_USD,
                    help="hard spend limit, counted with the full runs' ledger")
    args = ap.parse_args()
    hashes = assert_frozen([TEST_PATH])
    source = json.loads((args.run / "results.json").read_text(encoding="utf-8"))
    pipe = load_pipeline(red_flag_check=False)
    same = {"llm": pipe.llm.model, "prompt_version": PROMPT_VERSION,
            "llm_reasoning_effort": pipe.config.llm_reasoning_effort,
            "kb_fingerprint": pipe.kb.fingerprint, "tau_high": pipe.config.tau_high,
            "tau_low": pipe.config.tau_low, "embedding_model": pipe.config.embedding_model,
            "query_sha256": hashes}
    differs = [k for k, v in same.items() if source[k] != v]
    if differs:
        raise SystemExit(f"not the same setup as {args.run.name}: {', '.join(differs)}")
    queries = {q.id: q for q in load_queries(TEST_PATH)}
    chosen = [queries[r["id"]] for r in source["rows"] if r.get("outcome") == SELECTED]
    pipe.llm = Metered(pipe.llm, limit_usd=args.max_usd, ledger=LEDGER)
    pipe.cache_dir = DEFAULT_CACHE
    before = totals(read_ledger(LEDGER))
    run = f"second_turn_{datetime.now():%Y%m%d_%H%M%S}"
    rows: list[dict] = []
    counts: Counter = Counter()
    drafted: set[str] = set()
    for q in chosen:  # a stop keeps nothing but the cache, so a rerun costs nothing twice
        row, found = second_turn_row(pipe, q)
        rows.append(row)
        if row.get("prompt_sha") not in drafted:
            counts += found
            if found["drafts"]:  # a failed call leaves the prompt for a later query to draft
                drafted.add(row.get("prompt_sha"))
    after = totals(read_ledger(LEDGER))
    out = summarise(rows, counts)
    meta = {"run": run, "replays": source["run"],
            "pipeline_files": file_hashes(PIPELINE_FILES),
            "spend": {k: after[k] - before[k] for k in ("calls", "cost_usd")},
            "model_red_flag_check": pipe.red_flag_check}
    (RUNS / run).mkdir(parents=True, exist_ok=True)
    (RUNS / run / "results.json").write_text(
        json.dumps({**meta, **same, **out, "rows": rows}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    text = table(out, meta | same)
    TABLES.mkdir(parents=True, exist_ok=True)
    (TABLES / "second_turn.md").write_text(text, encoding="utf-8")
    print(text)
    print(json.dumps(meta["spend"]))


if __name__ == "__main__":
    main()

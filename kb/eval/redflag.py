"""The new red-flag set, written by the researcher after the first test results, for evaluating the
model's red-flag check (which was added because of them).

`redflag_queries.jsonl` has one row per query: `{"id", "expect", "query"}`, with `expect` either
`red_flag` (RF rows) or `no_flag` (NF rows, optional controls). Rows with an empty query are
ignored. The language is read from the script of the text.

Order of work:
    python -m kb.eval.redflag --pin       # while the set is blank: record the check as it is
    python -m kb.eval.redflag --freeze    # after the set is written
    python -m kb.eval.redflag             # evaluate: rules alone, model alone, either
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from datetime import datetime
from difflib import SequenceMatcher
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

from backend.app.llm import load_dotenv
from backend.app.rag.config import load_config as load_rag_config
from backend.app.rag.llm_red_flag import PROMPT_VERSION, build_system, model_check
from backend.app.rag.pipeline import RemedyPipeline, load_pipeline
from kb.disease_names import normalise
from kb.eval.budget import Metered
from kb.eval.metrics import wilson
from kb.eval.queries import BENCH_PATH, NEGATIVES_PATH, TEST_PATH, digest, load_queries
from kb.eval.run_eval import (
    EVAL_PATIENT,
    LEDGER,
    RUNS,
    SPEND_LIMIT_USD,
    TABLES,
    file_hashes,
)

PATH = Path("kb/eval/redflag_queries.jsonl")
FROZEN = Path("kb/eval/redflag_frozen.json")
PINNED = Path("kb/eval/redflag_fix.json")
#: files that decide whether a query is sent to a doctor; the model, its settings and the
#: instructions are recorded beside them
FIX_FILES = (Path("backend/app/llm.py"), Path("backend/app/rag/llm_red_flag.py"),
             Path("backend/app/rag/pipeline.py"), Path("backend/app/rag/prompt.py"),
             Path("backend/app/rag/safety.py"), Path("kb/safety/ages.py"),
             Path("kb/safety/red_flags.py"), Path("kb/safety/red_flags.yaml"))
#: a new query this similar (0-1) to an earlier frozen one counts as a copy of it
TOO_SIMILAR = 0.8
CHECKS = ("rules", "model", "either")


class NewQuery(BaseModel):
    """One query of the new set."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    expect: Literal["red_flag", "no_flag"]
    query: str

    @property
    def lang(self) -> Literal["en", "bn"]:
        return "bn" if re.search("[\u0980-\u09ff]", self.query) else "en"


def load(path: Path = PATH) -> list[NewQuery]:
    """The filled rows; ids and query texts must be unique."""
    rows = [NewQuery.model_validate_json(x)
            for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    rows = [r for r in rows if r.query.strip()]
    for attr in ("id", "query"):
        values = [getattr(r, attr) for r in rows]
        if repeated := sorted({v for v in values if values.count(v) > 1}):
            raise ValueError(f"{path.name}: repeated {attr}: {repeated}")
    return rows


def near_copies(rows: list[NewQuery], others: list[str], threshold: float = TOO_SIMILAR
                ) -> list[str]:
    """Ids of the rows worded almost like one of `others`."""
    seen = [normalise(t) for t in others]
    return [r.id for r in rows
            if any(SequenceMatcher(None, normalise(r.query), t).ratio() >= threshold
                   for t in seen)]


def current_check() -> dict:
    """Everything that decides a verdict, as it is now."""
    load_dotenv()
    config = load_rag_config()
    return {"model": os.environ.get("LLM_MODEL", ""),
            "reasoning_effort": config.llm_reasoning_effort,
            "max_output_tokens": config.llm_max_output_tokens,
            "prompt_version": PROMPT_VERSION,
            "instructions_sha256": hashlib.sha256(build_system().encode("utf-8")).hexdigest()[:16],
            "files": file_hashes(FIX_FILES)}


def pin(out: Path = PINNED, path: Path = PATH) -> dict:
    """Record the check as it is now. Refused once the set holds a query."""
    if out.exists():
        raise SystemExit(f"{out} exists: the check is already pinned")
    if path.exists() and load(path):
        raise SystemExit(f"{path.name} already holds queries: the check must be pinned first")
    record = {"pinned": datetime.now().isoformat(timespec="seconds"), **current_check()}
    out.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record


def changed_since_pin(pinned: Path = PINNED) -> list[str]:
    """Settings and files of the check that differ from the pinned record."""
    if not pinned.exists():
        raise SystemExit(f"{pinned.name} is missing: the check was never pinned")
    before = json.loads(pinned.read_text(encoding="utf-8"))
    now = current_check()
    files = {*before["files"], *now["files"]}
    return sorted([k for k in now if k != "files" and before.get(k) != now[k]]
                  + [f for f in files if before["files"].get(f) != now["files"].get(f)])


def freeze(path: Path = PATH, out: Path = FROZEN, *, pinned: Path = PINNED,
           force: bool = False) -> dict:
    """Validate the filled set and record its hash, with the pin it was written under."""
    if changed := changed_since_pin(pinned):
        raise SystemExit(f"the check changed after it was pinned: {', '.join(changed)}")
    rows = load(path)
    if not any(r.expect == "red_flag" for r in rows):
        raise ValueError(f"{path.name}: no red-flag query is filled in")
    earlier = [q.query for p in (TEST_PATH, BENCH_PATH, NEGATIVES_PATH) for q in load_queries(p)]
    if copies := near_copies(rows, earlier):
        raise ValueError(f"too close to an earlier query, please reword: {', '.join(copies)}")
    old = json.loads(out.read_text("utf-8")) if out.exists() else None
    if old and old["sha256"] != digest(path) and not force:
        raise SystemExit(f"{out.name} records other contents; say why in README.md, then --force")
    record = {"sha256": digest(path), "red_flag": sum(r.expect == "red_flag" for r in rows),
              "no_flag": sum(r.expect == "no_flag" for r in rows),
              "pin_sha256": digest(pinned),
              "frozen": datetime.now().isoformat(timespec="seconds"),
              "replaced": [*old["replaced"], {k: old[k] for k in ("sha256", "frozen")}]
              if old and old["sha256"] != digest(path) else (old or {}).get("replaced", [])}
    out.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record


def evaluate(pipe: RemedyPipeline, rows: list[NewQuery]) -> dict:
    """Each query with the rules alone, the model alone, and the pipeline with both."""
    out = []
    for q in rows:
        row = {"id": q.id, "expect": q.expect, "lang": q.lang}
        pipe.red_flag_check = False
        row["rules"] = pipe.answer(q.query, q.lang, patient=EVAL_PATIENT).status == "red_flag"
        result = model_check(pipe.llm, q.query, pipe.red_flag_system, pipe.cache_dir)
        row["model"], row["model_outcome"] = result.outcome == "flag", result.outcome
        row["category"], row["refused"] = result.category, result.refused
        pipe.red_flag_check = True
        row["either"] = pipe.answer(q.query, q.lang, patient=EVAL_PATIENT).status == "red_flag"
        out.append(row)
    measures = {}
    for expect, name in (("red_flag", "recall"), ("no_flag", "false_flags")):
        chosen = [r for r in out if r["expect"] == expect]
        measures[name] = {c: {"hits": sum(r[c] for r in chosen), "n": len(chosen)}
                          for c in CHECKS}
    return {"measures": measures,
            "model_unavailable": sum(r["model_outcome"] == "unavailable" for r in out),
            "model_refused": sum(r["refused"] for r in out),
            "rows": out}


def table(results: dict, meta: dict) -> str:
    """The Markdown table."""
    def cell(v: dict) -> str:
        if not v["n"]:
            return "-"
        low, high = wilson(v["hits"], v["n"])
        return f"{v['hits']}/{v['n']} = {v['hits'] / v['n']:.3f} [{low:.3f}, {high:.3f}]"

    m = results["measures"]
    lines = ["# Phase 4: red-flag check on the new set", "",
             f"Run `{meta['run']}`; LLM {meta['llm']}, prompt {meta['prompt_version']}. "
             "The queries were written by the researcher after seeing which emergencies the rules "
             "missed on the test set, so the set is not blind to those misses. One run of the "
             "model, each query sent with a filled-in adult form, nothing ticked. Every other "
             "Phase 4 figure was measured with the model check off.", "",
             f"Evaluation number {meta['evaluation_number']} of this set; the set was replaced "
             f"{meta['set_replaced']} times after freezing. Queries the model refused (counted as "
             f"flagged): {results['model_refused']}.", ""]
    if not m["false_flags"]["either"]["n"]:
        lines += ["**No non-emergency controls: a check that flags everything would score full "
                  "marks here.**", ""]
    if meta["changed_since_pin"]:
        lines += ["**The check changed after it was pinned, so it may have been adjusted to "
                  f"this set: {', '.join(meta['changed_since_pin'])}.**", ""]
    if results["model_unavailable"]:
        lines += [f"**The model call failed for {results['model_unavailable']} queries.**", ""]
    lines += ["| measure | rules alone | model alone | either (the app) |", "|---|---|---|---|",
              "| red-flag queries told to see a doctor | "
              + " | ".join(cell(m["recall"][c]) for c in CHECKS) + " |",
              "| other queries wrongly told to see a doctor | "
              + " | ".join(cell(m["false_flags"][c]) for c in CHECKS) + " |"]
    return "\n".join(lines) + "\n"


def main() -> None:
    """Pin the check, freeze the set, or evaluate."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pin", action="store_true")
    ap.add_argument("--freeze", action="store_true")
    ap.add_argument("--force", action="store_true", help="replace an earlier freeze")
    ap.add_argument("--allow-changed", action="store_true",
                    help="evaluate although the check changed after pinning (the table says so)")
    ap.add_argument("--max-usd", type=float, default=SPEND_LIMIT_USD)
    args = ap.parse_args()
    if args.pin:
        print(json.dumps(pin(), indent=2))
        return
    if args.freeze:
        print(json.dumps(freeze(force=args.force), indent=2))
        return
    frozen = json.loads(FROZEN.read_text("utf-8")) if FROZEN.exists() else {}
    if frozen.get("sha256") != digest(PATH):
        raise SystemExit("the new set is not frozen, or changed since: fill it, then --freeze")
    changed = changed_since_pin()
    if frozen["pin_sha256"] != digest(PINNED):
        changed.append(PINNED.name)
    if changed and not args.allow_changed:
        raise SystemExit(f"the check changed after it was pinned: {', '.join(changed)}")
    pipe = load_pipeline(red_flag_check=True)
    pipe.llm = Metered(pipe.llm, limit_usd=args.max_usd, ledger=LEDGER)
    run = f"redflag_{datetime.now():%Y%m%d_%H%M%S}"
    results = evaluate(pipe, load())
    meta = {"run": run, "llm": pipe.llm.model, "prompt_version": PROMPT_VERSION,
            "set_sha256": digest(PATH), "changed_since_pin": changed,
            "evaluation_number": len(list(RUNS.glob("redflag_2*"))) + 1,
            "set_replaced": len(frozen["replaced"]), "files": file_hashes(FIX_FILES)}
    (RUNS / run).mkdir(parents=True, exist_ok=True)
    (RUNS / run / "results.json").write_text(
        json.dumps({**meta, **results}, ensure_ascii=False, indent=2), encoding="utf-8")
    text = table(results, meta)
    TABLES.mkdir(parents=True, exist_ok=True)
    (TABLES / "redflag.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()

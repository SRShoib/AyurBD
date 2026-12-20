"""Write `kb/eval/review.md`: every query with its expected outcome and gold disease names,
so the researcher can check the Bangla wording and the labels before the sets are frozen.

Run: `python -m kb.eval.review_sheet`
"""

from __future__ import annotations

from pathlib import Path

from kb.disease_names import load_groups
from kb.eval.queries import (
    BENCH_PATH,
    EVAL_DIR,
    NEGATIVES_PATH,
    TEST_PATH,
    Query,
    load_queries,
)
from kb.schema import Disease

KB_DISEASES = Path("data/processed/kb/diseases.jsonl")
SETS = (("Benchmark (development)", BENCH_PATH),
        ("Out-of-scope development queries", NEGATIVES_PATH),
        ("Test set", TEST_PATH))


def _label(disease: Disease) -> str:
    flag = ", RED FLAG" if disease.red_flag else ""
    return f"{disease.name_english} ({disease.id}{flag})"


def _table(queries: list[Query], diseases: dict[str, Disease]) -> list[str]:
    lines = ["| id | query | kind | expected | gold diseases |", "|---|---|---|---|---|"]
    for q in queries:
        gold = "; ".join(_label(diseases[i]) for i in q.gold_disease_ids) or "-"
        lines.append(f"| {q.id} | {q.query} | {q.kind} | {q.expect} | {gold} |")
    return lines


def main() -> None:
    """Build the review sheet from the three query files and the KB."""
    records = [Disease.model_validate_json(x)
               for x in KB_DISEASES.read_text(encoding="utf-8").splitlines()]
    diseases = {d.id: d for d in records}
    groups = load_groups(diseases)
    out = ["# Query-set review", "", "## Disease groups applied", ""]
    for group in sorted({g for g in groups.values() if len(g) > 1}):
        out.append("- " + " = ".join(_label(diseases[i]) for i in group))
    for title, path in SETS:
        out += ["", f"## {title}", "", *_table(load_queries(path), diseases)]
    (EVAL_DIR / "review.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print(EVAL_DIR / "review.md")


if __name__ == "__main__":
    main()

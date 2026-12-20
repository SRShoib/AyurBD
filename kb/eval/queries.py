"""Load and validate the query sets.

`bench_queries.jsonl` is the development set (embedding choice, resolver thresholds).
`queries.jsonl` is the test set: nothing may be tuned on it.

After the researcher has checked them: `python -m kb.eval.queries --freeze`. The evaluation
scripts refuse to run on a file that is not frozen or has changed since.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, model_validator

EVAL_DIR = Path(__file__).parent
BENCH_PATH = EVAL_DIR / "bench_queries.jsonl"
TEST_PATH = EVAL_DIR / "queries.jsonl"
NEGATIVES_PATH = EVAL_DIR / "dev_negatives.jsonl"
FROZEN_PATH = EVAL_DIR / "frozen.json"
QUERY_FILES = (BENCH_PATH, NEGATIVES_PATH, TEST_PATH)
#: test queries whose exact wording was used while writing rules or unit tests; never scored.
#: Replace one with a new query under a new id to get it counted.
SEEN_IN_DEVELOPMENT = frozenset({"T110", "T128", "T141", "T150"})


#: outcomes where the resolver is scored against `gold_disease_ids`
RESOLVABLE = frozenset({"remedy", "remedy_no_dose"})


class NotFrozenError(RuntimeError):
    """A query file was not frozen after review, or changed afterwards."""


class Query(BaseModel):
    """One evaluation query. `gold_disease_ids` lists every record that is a correct answer."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    query: str
    lang: Literal["en", "bn", "bn_rom"]
    kind: Literal["english", "bangla", "sanskrit", "misspelling", "red_flag", "out_of_scope",
                  "child_no_age", "child_5_15"]
    expect: Literal["remedy", "remedy_no_dose", "red_flag", "no_match", "ask_age"]
    gold_disease_ids: list[str]

    @model_validator(mode="after")
    def _gold_matches_expect(self) -> Query:
        if (self.expect in RESOLVABLE) != bool(self.gold_disease_ids):
            raise ValueError(f"{self.id}: gold ids are required for, and only for, {RESOLVABLE}")
        return self


def load_queries(path: Path) -> list[Query]:
    """Read a JSONL query file and check that ids and query strings are unique."""
    queries = [Query.model_validate_json(line)
               for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    for attr in ("id", "query"):
        values = [getattr(q, attr) for q in queries]
        repeated = sorted({v for v in values if values.count(v) > 1})
        if repeated:
            raise ValueError(f"{path.name}: repeated {attr}: {repeated}")
    return queries


def digest(path: Path) -> str:
    """sha256 of a query file, independent of the line-ending style of the checkout."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def freeze(paths: Sequence[Path] = QUERY_FILES, out: Path = FROZEN_PATH, *,
           force: bool = False) -> dict[str, str]:
    """Validate the files and record their hashes. An existing record that differs is only
    replaced with `force`, so a change after freezing cannot pass unnoticed."""
    for p in paths:
        load_queries(p)
    hashes = {p.name: digest(p) for p in paths}
    if out.exists() and not force and json.loads(out.read_text(encoding="utf-8")) != hashes:
        raise NotFrozenError(f"{out.name} records other contents; say why in README.md, then "
                             "use --force")
    out.write_text(json.dumps(hashes, indent=2) + "\n", encoding="utf-8")
    return hashes


def assert_frozen(paths: Sequence[Path], frozen: Path = FROZEN_PATH) -> dict[str, str]:
    """The hashes of `paths`, only if each matches its frozen value."""
    recorded = json.loads(frozen.read_text(encoding="utf-8")) if frozen.exists() else {}
    changed = [p.name for p in paths if recorded.get(p.name) != digest(p)]
    if changed:
        raise NotFrozenError(f"not frozen, or changed since: {', '.join(changed)}; after review "
                             "run `python -m kb.eval.queries --freeze`")
    return {p.name: recorded[p.name] for p in paths}


def main() -> None:
    """Freeze the query files."""
    ap = argparse.ArgumentParser(description="Freeze the reviewed query files.")
    ap.add_argument("--freeze", action="store_true", required=True)
    ap.add_argument("--force", action="store_true", help="replace an earlier freeze")
    args = ap.parse_args()
    for name, value in freeze(force=args.force).items():
        print(f"{name}  {value}")


if __name__ == "__main__":
    main()

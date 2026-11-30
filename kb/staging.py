"""Staged records: a validated KB record kept next to the raw source text it came from.

Every ingest/extract step writes `data/processed/kb/staging/<source>.jsonl`, one line per
record: `{"kind", "record", "raw_text", "aux", "flags"}`. `raw_text` is the verbatim source
text used for human and kb-verifier checks; `aux` holds source facts with no schema field
(e.g. MPBD synonyms) for later linking; `flags` lists issues found while parsing.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from kb.schema import Disease, Formulation, Plant

KINDS: dict[str, type[Plant] | type[Disease] | type[Formulation]] = {
    "plant": Plant,
    "disease": Disease,
    "formulation": Formulation,
}


@dataclass
class Staged:
    """A KB record plus its raw source text, extra source facts and parse flags."""

    kind: str
    record: Plant | Disease | Formulation
    raw_text: str | dict[str, Any]
    aux: dict[str, Any] = field(default_factory=dict)
    flags: list[str] = field(default_factory=list)

    def to_json(self) -> dict[str, Any]:
        """JSON-serialisable form of this staged record."""
        return {"kind": self.kind, "record": self.record.model_dump(mode="json"),
                "raw_text": self.raw_text, "aux": self.aux, "flags": self.flags}

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> Staged:
        """Rebuild (and re-validate) a staged record."""
        model = KINDS[d["kind"]]
        return cls(d["kind"], model.model_validate(d["record"]), d["raw_text"],
                   d.get("aux", {}), d.get("flags", []))


def write_staged(path: Path, items: list[Staged]) -> None:
    """Write staged records as JSONL (UTF-8, one record per line, stable key order)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for it in items:
            f.write(json.dumps(it.to_json(), ensure_ascii=False, sort_keys=True) + "\n")


def read_staged(path: Path) -> list[Staged]:
    """Read and re-validate a staging JSONL file."""
    with path.open(encoding="utf-8") as f:
        return [Staged.from_json(json.loads(line)) for line in f if line.strip()]

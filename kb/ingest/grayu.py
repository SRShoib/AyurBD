"""GRAYU supplementary tables S1 and S2 (docx) -> disease vocabulary.

- S1 (`Ayurvedic Term | Description`): Ayurvedic term -> English meaning (glossary).
- S2 (`Ayurvedic Term | DOID | MESH ID | SYMP ID | Disease Node Label`): disease term ->
  ontology ids. Multiple values in a cell are `;`-separated.

These tables hold no formulation-disease links (decided 2026-11-29: vocabulary only). Output is
not KB records but `staging/GRAYU_terms.jsonl`, used by normalize to give Disease records
English names, synonyms and `mesh_id`. Read with stdlib zipfile + ElementTree (no python-docx).

Usage: python -m kb.ingest.grayu [--config kb/config/sources.yaml]
"""

from __future__ import annotations

import argparse
import json
import re
import zipfile
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

from kb.config import KBConfig, load_config
from kb.textnorm import clean_spaces

SOURCE_ID = "GRAYU"
_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
S1_HEADER = ["ayurvedic term", "description"]
S2_HEADER = ["ayurvedic term", "doid", "mesh id", "symp id", "disease node label"]


def _cell_text(tc: ET.Element) -> str:
    """Cell text: paragraphs and line breaks/tabs become spaces (words never run together)."""
    def para(p: ET.Element) -> str:
        out = []
        for el in p.iter():
            if el.tag == f"{_W}t":
                out.append(el.text or "")
            elif el.tag in (f"{_W}br", f"{_W}cr", f"{_W}tab"):
                out.append(" ")
            elif el.tag == f"{_W}noBreakHyphen":
                out.append("-")
        return "".join(out)

    return clean_spaces(" ".join(para(p) for p in tc.iter(f"{_W}p")))


def read_docx_tables(path: Path) -> list[list[list[str]]]:
    """All top-level tables in a .docx as lists of rows of cell texts."""
    with zipfile.ZipFile(path) as z:
        root = ET.fromstring(z.read("word/document.xml"))
    body = root.find(f"{_W}body")
    tables = []
    for tbl in body.iter(f"{_W}tbl"):
        rows = [[_cell_text(tc) for tc in tr.findall(f"{_W}tc")] for tr in tbl.findall(f"{_W}tr")]
        tables.append(rows)
    return tables


def _split(cell: str) -> list[str]:
    return [x.strip() for x in cell.split(";") if x.strip()]


def split_terms(cell: str) -> list[str]:
    """S1 term cell: alternatives are separated by ';' or '/' ('Mootra /Mutra')."""
    return [x.strip() for x in re.split(r"[;/]", cell) if x.strip()]


def _find_table(tables: list[list[list[str]]], header: list[str]) -> tuple[int, list[list[str]]]:
    hits = [(i, t) for i, t in enumerate(tables)
            if t and [c.lower() for c in t[0][: len(header)]] == header]
    if len(hits) != 1:
        raise ValueError(f"expected one table with header {header}, found {len(hits)}")
    return hits[0]


def ingest_grayu(cfg: KBConfig) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Return GRAYU S1/S2 vocabulary rows (each with its raw cells) and summary counts."""
    tables = read_docx_tables(cfg.source(SOURCE_ID).path)
    t1_idx, s1 = _find_table(tables, S1_HEADER)
    t2_idx, s2 = _find_table(tables, S2_HEADER)
    out: list[dict[str, Any]] = []
    for r, cells in enumerate(s1[1:], start=1):
        if len(cells) < 2 or not cells[0]:
            continue
        out.append({"table": "S1", "ref": f"GRAYU/S1#{r}", "terms": split_terms(cells[0]),
                    "description": cells[1], "raw": cells})
    for r, cells in enumerate(s2[1:], start=1):
        cells = (cells + [""] * 5)[:5]
        if not cells[0]:
            continue
        out.append({"table": "S2", "ref": f"GRAYU/S2#{r}", "terms": _split(cells[0]),
                    "doids": _split(cells[1]), "mesh_ids": _split(cells[2]),
                    "symp_ids": _split(cells[3]), "labels": _split(cells[4]), "raw": cells})
    stats = {"s1_rows": sum(o["table"] == "S1" for o in out),
             "s2_rows": sum(o["table"] == "S2" for o in out),
             "s2_with_mesh": sum(bool(o.get("mesh_ids")) for o in out),
             "tables_in_docx": len(tables), "s1_table": t1_idx, "s2_table": t2_idx}
    return out, stats


def main() -> None:
    """CLI: ingest GRAYU S1/S2 and write `staging/GRAYU_terms.jsonl`."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="kb/config/sources.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    rows, stats = ingest_grayu(cfg)
    out = cfg.processed_dir / "staging" / "GRAYU_terms.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
    print(f"{out}: {stats}")


if __name__ == "__main__":
    main()

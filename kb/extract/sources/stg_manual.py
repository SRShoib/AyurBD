"""Hand transcripts of AYUSH STG tables the rule-based parser cannot read (user decision
2026-11-30: the dermatological 'Table 9: ... Dadru Kushtha', pdf 70-72, prints no column header).

A transcript is one JSON file in `data/processed/kb/raw/<SOURCE>/manual/`, copied by hand from
the page images (copy-only; footnote markers listed separately). On loading, every cell is
checked against the PDF text layer (`check_value`); a cell that is not on its page is an error.
Rows become `StgRow`s and are staged with the parsed rows (`ayush_stg.build_stg`).

Usage: python -m kb.extract.sources.stg_manual review --source AYUSH_STG_dermatological
"""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from kb.config import KBConfig, load_config
from kb.extract.llm_structurer import check_value
from kb.extract.pdf_text import raw_page_dir, read_pages
from kb.extract.sources.ayush_stg import ROUTE_SUBHEADING, Cell, StgRow

CELLS = ("drug", "dosage_form", "dose", "time", "duration", "anupana")


class ManualRow(BaseModel):
    """One transcribed table row (cells exactly as printed)."""

    model_config = ConfigDict(extra="forbid")
    pdf_page: int = Field(ge=1)
    group: str | None = None
    serial: str | None = None
    drug: str
    footnotes: list[str] = []
    dosage_form: str | None = None
    dose: str | None = None
    time: str | None = None
    duration: str | None = None
    anupana: str | None = None


class ManualTable(BaseModel):
    """One hand-transcribed table."""

    model_config = ConfigDict(extra="forbid")
    source_id: str
    caption: str
    chapter: str
    transcriber: str
    columns: list[Literal["serial", "drug", "dosage_form", "dose", "time", "duration",
                          "anupana"]]
    column_note: str
    table_note: str | None = None
    rows: list[ManualRow] = Field(min_length=1)


def manual_dir(cfg: KBConfig, source_id: str) -> Path:
    """Folder of the hand transcripts of one source."""
    return raw_page_dir(cfg, source_id) / "manual"


def load_tables(cfg: KBConfig, source_id: str) -> list[ManualTable]:
    """All hand-transcribed tables of a source (none if the folder does not exist)."""
    folder = manual_dir(cfg, source_id)
    return [ManualTable.model_validate_json(p.read_text(encoding="utf-8"))
            for p in sorted(folder.glob("*.json"))] if folder.exists() else []


def check_table(cfg: KBConfig, table: ManualTable) -> list[str]:
    """Every cell must be on its page's text layer; returns the failures."""
    raw = raw_page_dir(cfg, table.source_id)
    bad = []
    for r in table.rows:
        text = (raw / f"p{r.pdf_page:04d}.txt").read_text(encoding="utf-8")
        for name in CELLS:
            v = getattr(r, name)
            if v:
                status, detail = check_value(v, text)
                if status == "rejected":
                    bad.append(f"p{r.pdf_page} {r.serial} {r.drug!r} {name}: {detail}")
    return bad


def manual_rows(cfg: KBConfig, source_id: str) -> list[StgRow]:
    """StgRows of all hand transcripts of a source; raises if a cell is not on its page."""
    printed = {p.pdf_page: p.printed_page for p in read_pages(raw_page_dir(cfg, source_id))}
    out = []
    for table in load_tables(cfg, source_id):
        bad = check_table(cfg, table)
        if bad:
            raise ValueError(f"{table.caption}: cells not on the page: {bad}")
        for r in table.rows:
            cells = {k: Cell(getattr(r, k) or "", r.footnotes if k == "drug" else [],
                             getattr(r, k) or "") for k in CELLS}
            route = r.group if r.group and ROUTE_SUBHEADING.match(r.group) else None
            row = StgRow(r.pdf_page, printed.get(r.pdf_page), table.chapter, table.caption,
                         table.caption.split(":")[0].replace("Table", "").strip(), None,
                         cells, route=route, group=r.group, level_basis=None, manual=True)
            out.append(row)
    return out


def write_review(cfg: KBConfig, source_id: str, out: Path) -> int:
    """Side-by-side HTML: page image | transcribed rows (same idea as the BD_TG review)."""
    parts = ["<!doctype html><html><head><meta charset='utf-8'><title>STG hand transcripts"
             "</title><style>body{font:13px system-ui,sans-serif;margin:16px}"
             ".pg{display:grid;grid-template-columns:minmax(0,48%) minmax(0,52%);gap:16px;"
             "margin-bottom:40px;border-top:2px solid #444;padding-top:12px}"
             ".pg img{width:100%;border:1px solid #999}table{border-collapse:collapse;"
             "width:100%}td,th{border:1px solid #bbb;padding:3px 5px;vertical-align:top;"
             "text-align:left}th{background:#eee}.note{background:#f4f4f4;padding:8px}"
             "</style></head><body><h1>Hand-transcribed STG tables</h1>"]
    n = 0
    for table in load_tables(cfg, source_id):
        bad = check_table(cfg, table)
        parts.append(f"<h2>{html.escape(table.caption)}</h2><div class='note'>"
                     f"{html.escape(table.column_note)}<br><br>"
                     f"{html.escape(table.table_note or '')}<br><br>Cells not on the page "
                     f"text layer: {len(bad)}</div>")
        for page in sorted({r.pdf_page for r in table.rows}):
            img = Path("../raw") / source_id / f"p{page:04d}.png"
            rows = [r for r in table.rows if r.pdf_page == page]
            n += len(rows)
            parts.append(f"<div class='pg'><div><h3>PDF page {page}</h3><a href='{img.as_posix()}'>"
                         f"<img src='{img.as_posix()}'></a></div><div><table><tr><th>group</th>"
                         "<th>#</th>" + "".join(f"<th>{c}</th>" for c in CELLS) + "</tr>")
            for r in rows:
                drug = html.escape(r.drug) + (f"<sup>{','.join(r.footnotes)}</sup>"
                                              if r.footnotes else "")
                cells = "".join(f"<td>{html.escape(getattr(r, c) or '')}</td>"
                                for c in CELLS[1:])
                parts.append(f"<tr><td>{html.escape(r.group or '')}</td><td>{r.serial}</td>"
                             f"<td>{drug}</td>{cells}</tr>")
            parts.append("</table></div></div>")
    parts.append("</body></html>")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(parts), encoding="utf-8")
    return n


def main() -> None:
    """CLI: write the review page and report the text-layer check."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=["review"])
    ap.add_argument("--source", default="AYUSH_STG_dermatological")
    ap.add_argument("--config", default="kb/config/sources.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    out = cfg.processed_dir / "review" / f"{args.source.lower()}_manual.html"
    n = write_review(cfg, args.source, out)
    bad = [b for t in load_tables(cfg, args.source) for b in check_table(cfg, t)]
    print(json.dumps({"rows": n, "cells_not_on_page": bad, "review": str(out)}, indent=1))


if __name__ == "__main__":
    main()

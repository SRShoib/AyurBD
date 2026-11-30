"""BD_TG (DGHS Treatment Guideline for Ayurvedic Medicine, 2006; 71 scanned pages).

The PDF has no text layer. Pages are transcribed from the 300-dpi renders
(`data/processed/kb/raw/BD_TG/p0001.png`) by Claude reading the images (user decision
2026-11-29; no paid API), in batches of 10 pages, copy-only:
- one JSON per page in `data/processed/kb/raw/BD_TG/transcribed/p0001.json` with the
  structurer's row format (`kb.extract.llm_structurer.MedicineRow`) plus page metadata;
- text copied exactly as printed; a cell that cannot be read with certainty is `UNCLEAR`.

Cross-check: Tesseract OCR of each page (`p0001.ocr.txt`, written by `kb.extract.pdf_text`).
Every number in a row's dose/duration must occur in the OCR text; rows where it does not are
listed in `kb/reports/bd_tg_ocr_disagreements.csv` for a human look at the page image.

Usage:
  python -m kb.extract.sources.bd_tg crops --pages 1-10 --out <dir>   # 2x crops for reading
  python -m kb.extract.sources.bd_tg check --pages 1-10                # validate + OCR check
"""

from __future__ import annotations

import argparse
import csv
import html
import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from PIL import Image
from pydantic import BaseModel, ConfigDict, model_validator

from kb.config import KBConfig, load_config
from kb.extract.llm_structurer import MedicineRow, numbers
from kb.extract.pdf_text import raw_page_dir, read_pages
from kb.safety.hazards import find_hazards, load_hazards

SOURCE_ID = "BD_TG"
UNCLEAR = "UNCLEAR"
TRANSCRIBER = "claude-vision (manual page transcription, copy-only)"
CHECK_FIELDS = ("dose", "duration")


class TGRow(MedicineRow):
    """A BD_TG table row plus two review flags (user decisions, 2026-11-29).

    dose_alignment: "inferred" when the dose column is printed out of line with the drug
    names and doses were matched to drugs by reading order (counts and units agree).
    dose_suspect: True when the printed dose looks like a misprint (e.g. 'ml' for a tablet);
    the text is kept as printed, but the app must not show it (see kb.safety.dose_display).
    note_scope: "block" when the contraindication text is one note applied to every row of its
    disease/group block (the block rule), "row" when it sits beside or names this row.
    route_conflict: True when the printed route contradicts the row's own dose text (e.g. "O.A"
    for an external ointment); `route` is then left empty and the page note keeps the printed value.
    form_alignment / route_alignment / dose_alignment "ambiguous": the text is legible and copied
    verbatim from the drug's line band, but the column is printed out of step so the row it
    belongs to is uncertain (user decision: UNCLEAR only for unreadable text).
    """

    dose_alignment: Literal["as_printed", "inferred", "ambiguous"] = "as_printed"
    dose_suspect: bool = False
    note_scope: Literal["row", "block"] = "row"
    route_conflict: bool = False
    form_alignment: Literal["as_printed", "ambiguous"] = "as_printed"
    route_alignment: Literal["as_printed", "ambiguous"] = "as_printed"

    @model_validator(mode="after")
    def _v_ambiguous_dose(self) -> TGRow:
        if self.dose_alignment == "ambiguous" and not self.dose_suspect:
            raise ValueError("an ambiguous dose must also be dose_suspect")
        return self


class PageTranscript(BaseModel):
    """One transcribed BD_TG page.

    `display=False` marks reference-only pages (purification / shodhana methods, user decision
    2026-11-29): their text is kept in `reference_text` for verification and the thesis, but they
    hold no rows and nothing from them may reach the app (`iter_kb_rows` skips them).
    """

    model_config = ConfigDict(extra="forbid")

    pdf_page: int
    printed_page: int | None
    transcriber: str
    has_medicine_table: bool
    page_note: str = ""
    rows: list[TGRow] = []
    display: bool = True
    reference_text: str = ""

    @model_validator(mode="after")
    def _v_reference_only(self) -> PageTranscript:
        if not self.display and (self.rows or self.has_medicine_table):
            raise ValueError(f"p{self.pdf_page}: a display=False page must not hold rows")
        if self.reference_text and self.display:
            raise ValueError(f"p{self.pdf_page}: reference_text is only for display=False pages")
        return self


def parse_pages(spec: str) -> list[int]:
    """'1-10,15' -> [1, ..., 10, 15]."""
    out: list[int] = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def transcript_path(cfg: KBConfig, pdf_page: int) -> Path:
    """Where the transcript of one page lives."""
    return raw_page_dir(cfg, SOURCE_ID) / "transcribed" / f"p{pdf_page:04d}.json"


def load_transcript(path: Path) -> PageTranscript:
    """Read and validate one page transcript."""
    return PageTranscript.model_validate_json(path.read_text(encoding="utf-8"))


def iter_kb_rows(cfg: KBConfig) -> Iterator[tuple[PageTranscript, TGRow]]:
    """All rows that may enter the KB, page by page. Pages with display=False are skipped, so
    purification methods never reach the app."""
    folder = raw_page_dir(cfg, SOURCE_ID) / "transcribed"
    for path in sorted(folder.glob("p*.json")):
        t = load_transcript(path)
        if not t.display:
            continue
        for row in t.rows:
            yield t, row


def make_crops(png: Path, out_dir: Path, overlap: float = 0.06) -> list[Path]:
    """Cut a page render into top and bottom halves (with overlap) for close reading."""
    out_dir.mkdir(parents=True, exist_ok=True)
    im = Image.open(png)
    w, h = im.size
    cut = int(h * (0.5 + overlap / 2))
    parts = {"a": (0, 0, w, cut), "b": (0, h - cut, w, h)}
    paths = []
    for tag, box in parts.items():
        p = out_dir / f"{png.stem}{tag}.png"
        im.crop(box).save(p)
        paths.append(p)
    return paths


@dataclass
class Disagreement:
    """A dose/duration cell whose numbers are not all found in the page OCR."""

    pdf_page: int
    printed_page: int | None
    row: int
    drug: str
    field: str
    value: str
    detail: str


def crosscheck(t: PageTranscript, ocr_text: str | None) -> tuple[str, list[Disagreement]]:
    """Check the numbers of every dose/duration cell against the page OCR.

    Only numbers are compared: OCR misreads letters too often ('pcs' -> 'pes') for word
    differences to mean anything, while a dose number missing from the OCR is worth a look
    at the page image. Returns (status, disagreements).
    """
    if not t.rows:
        return "no_rows", []
    if ocr_text is None:
        return "ocr_missing", []
    ocr_nums = set(numbers(ocr_text))
    out = []
    for i, row in enumerate(t.rows, start=1):
        for f in CHECK_FIELDS:
            v = getattr(row, f)
            if not v or v == UNCLEAR:
                continue
            missing = [n for n in numbers(v) if n not in ocr_nums]
            if missing:
                out.append(Disagreement(t.pdf_page, t.printed_page, i, row.drug, f, v,
                                        f"numbers not in OCR: {missing}"))
    return ("disagree" if out else "agree"), out


def batch_summary(cfg: KBConfig, pages: list[int]) -> dict[str, Any]:
    """Validate transcripts of `pages`, run the OCR check, write the disagreement CSV."""
    raw = raw_page_dir(cfg, SOURCE_ID)
    printed = {p.pdf_page: p.printed_page for p in read_pages(raw)}
    rows_total, unclear, missing, status = 0, 0, [], {}
    disagreements: list[Disagreement] = []
    for n in pages:
        path = transcript_path(cfg, n)
        if not path.exists():
            missing.append(n)
            continue
        t = load_transcript(path)
        if t.printed_page != printed[n]:
            raise ValueError(f"p{n}: printed_page {t.printed_page} != pages.csv {printed[n]}")
        rows_total += len(t.rows)
        unclear += sum(1 for r in t.rows for v in r.model_dump().values() if v == UNCLEAR)
        ocr = raw / f"p{n:04d}.ocr.txt"
        st, dis = crosscheck(t, ocr.read_text(encoding="utf-8") if ocr.exists() else None)
        status[n] = st
        disagreements += dis
    report = cfg.reports_dir / "bd_tg_ocr_disagreements.csv"
    old = []
    if report.exists():
        with report.open(encoding="utf-8") as f:
            old = [r for r in csv.DictReader(f) if int(r["pdf_page"]) not in pages]
    report.parent.mkdir(parents=True, exist_ok=True)
    fields = ["pdf_page", "printed_page", "row", "drug", "field", "value", "detail"]
    with report.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(old + [d.__dict__ for d in disagreements])
    return {"pages": len(pages), "missing": missing, "rows": rows_total,
            "unclear_cells": unclear, "ocr_status": status,
            "disagreements": [(d.pdf_page, d.row, d.drug, d.field, d.value) for d in disagreements]}


def write_review(cfg: KBConfig, pages: list[int], out: Path) -> None:
    """Side-by-side HTML for a human check: page image | transcribed rows, with UNCLEAR
    cells and OCR disagreements highlighted. Images are linked, not copied."""
    raw = raw_page_dir(cfg, SOURCE_ID)
    hazards = load_hazards()
    cols = ["disease", "group", "drug", "part_used", "dosage_form", "dose", "duration",
            "route", "contraindication"]
    parts = ["<!doctype html><html><head><meta charset='utf-8'><title>BD_TG review</title>",
             "<style>body{font:13px system-ui,sans-serif;margin:16px}"
             ".pg{display:grid;grid-template-columns:minmax(0,46%) minmax(0,54%);gap:16px;"
             "margin-bottom:40px;border-top:2px solid #444;padding-top:12px}"
             ".pg img{width:100%;border:1px solid #999}.rows{max-height:95vh;overflow:auto}"
             "table{border-collapse:collapse;width:100%}td,th{border:1px solid #bbb;"
             "padding:3px 5px;vertical-align:top;text-align:left}th{background:#eee;"
             "position:sticky;top:0}.u{background:#ffe08a}.d{background:#f7a8a8}"
             ".i{background:#bcd7ff}.s{background:#ffc47a}.b{background:#e2cdf5}.a{background:#c9ecc9}"
             ".h{background:#c00;color:#fff;padding:0 4px;border-radius:3px;font-size:11px}"
             ".note{background:#f4f4f4;padding:8px;margin:8px 0;white-space:pre-wrap}"
             "</style></head><body><h1>BD_TG transcription review</h1>"
             "<p><span class='u'>&nbsp;UNCLEAR&nbsp;</span> cell not readable / not assignable; "
             "<span class='d'>&nbsp;red&nbsp;</span> dose numbers not found in the page OCR; "
             "<span class='i'>&nbsp;blue&nbsp;</span> dose matched by reading order "
             "(dose_alignment=inferred); <span class='s'>&nbsp;orange&nbsp;</span> suspect dose "
             "(never shown in the app); <span class='b'>&nbsp;purple&nbsp;</span> contraindication "
             "applied to the whole block (note_scope=block); "
             "<span class='a'>&nbsp;green&nbsp;</span> legible but row uncertain "
             "(*_alignment=ambiguous); "
             "<span class='h'>toxic/heavy_metal</span> "
             "drug matches kb/safety/hazards.yaml.</p>"]
    for n in pages:
        t = load_transcript(transcript_path(cfg, n))
        ocr = raw / f"p{n:04d}.ocr.txt"
        _, dis = crosscheck(t, ocr.read_text(encoding="utf-8") if ocr.exists() else None)
        bad = {(d.row, d.field): d.detail for d in dis}
        img = Path("../raw/BD_TG") / f"p{n:04d}.png"
        parts.append(f"<div class='pg'><div><h2>PDF page {n} (printed {t.printed_page})</h2>"
                     f"<a href='{img.as_posix()}'><img src='{img.as_posix()}'></a></div>"
                     f"<div class='rows'><div class='note'>{html.escape(t.page_note)}</div>")
        if dis:
            parts.append("<p><b>OCR disagreements:</b> " + "; ".join(
                html.escape(f"row {d.row} {d.drug} {d.field} '{d.value}': {d.detail}")
                for d in dis) + "</p>")
        parts.append("<table><tr><th>#</th>" + "".join(f"<th>{c}</th>" for c in cols)
                     + "</tr>")
        for i, row in enumerate(t.rows, start=1):
            cells = []
            for c in cols:
                v = getattr(row, c)
                cls = "u" if v == UNCLEAR else ("d" if (i, c) in bad else "")
                if c == "dose" and not cls:
                    cls = ("s" if row.dose_suspect
                           else "i" if row.dose_alignment == "inferred" else "")
                if c == "contraindication" and not cls and row.note_scope == "block":
                    cls = "b"
                if not cls and _ambiguous(row, c):
                    cls = "a"
                if c == "route" and row.route_conflict:
                    cells.append("<td class='s'>(route conflict: see page note)</td>")
                    continue
                if c == "drug":
                    badges = "".join(f" <span class='h'>{h.kind}: {h.id}</span>"
                                     for h in find_hazards(f"{row.drug} {row.dose or ''}", hazards))
                    cells.append(f"<td class='{cls}'>{html.escape(v or '')}{badges}</td>")
                    continue
                title = f" title='{html.escape(bad[(i, c)])}'" if (i, c) in bad else ""
                cells.append(f"<td class='{cls}'{title}>{html.escape(v or '')}</td>")
            parts.append(f"<tr><td>{i}</td>{''.join(cells)}</tr>")
        parts.append("</table></div></div>")
    parts.append("</body></html>")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(parts), encoding="utf-8")


def _ambiguous(row: TGRow, col: str) -> bool:
    return {"dosage_form": row.form_alignment, "route": row.route_alignment,
            "dose": row.dose_alignment}.get(col) == "ambiguous"


def inferred_rows(cfg: KBConfig, pages: list[int]) -> list[tuple[PageTranscript, int]]:
    """(transcript, row index) of every row whose dose was matched by reading order."""
    out = []
    for n in pages:
        path = transcript_path(cfg, n)
        if path.exists():
            t = load_transcript(path)
            out += [(t, i) for i, r in enumerate(t.rows) if r.dose_alignment == "inferred"]
    return out


def write_inferred_review(cfg: KBConfig, pages: list[int], out: Path) -> int:
    """HTML for checking every inferred dose by hand: per page, the page image and each
    inferred row with the rest of its block, its suspect state and an empty check column.
    Returns the number of inferred rows."""
    found = inferred_rows(cfg, pages)
    by_page: dict[int, list[int]] = {}
    for t, i in found:
        by_page.setdefault(t.pdf_page, []).append(i)
    cols = ["drug", "dosage_form", "dose", "route"]
    parts = ["<!doctype html><html><head><meta charset='utf-8'>"
             "<title>BD_TG inferred doses</title><style>"
             "body{font:13px system-ui,sans-serif;margin:16px}"
             ".pg{display:grid;grid-template-columns:minmax(0,50%) minmax(0,50%);gap:16px;"
             "margin-bottom:40px;border-top:2px solid #444;padding-top:12px}"
             ".pg img{width:100%;border:1px solid #999}.rows{max-height:95vh;overflow:auto}"
             "table{border-collapse:collapse;width:100%;margin-bottom:10px}"
             "td,th{border:1px solid #bbb;padding:3px 5px;vertical-align:top;text-align:left}"
             "th{background:#eee}.i{background:#bcd7ff;font-weight:600}"
             ".s{background:#ffc47a}.ctx{color:#666}</style></head><body>",
             f"<h1>BD_TG: all {len(found)} inferred doses</h1>"
             "<p>Each blue row's dose was matched to its drug by reading order because the "
             "page prints doses out of line with the drug names. Grey rows are the rest of the "
             "same block, for context. <b>suspect</b> = yes means the line printed beside the "
             "drug shows a different dose, so the app hides the dose. Check each blue row "
             "against the image and note the result in the last column.</p>"]
    for n, idxs in by_page.items():
        t = load_transcript(transcript_path(cfg, n))
        img = Path("../raw/BD_TG") / f"p{n:04d}.png"
        parts.append(f"<div class='pg'><div><h2>PDF page {n} (printed {t.printed_page})</h2>"
                     f"<a href='{img.as_posix()}'><img src='{img.as_posix()}'></a></div>"
                     "<div class='rows'>")
        blocks = list(dict.fromkeys((t.rows[i].disease, t.rows[i].group) for i in idxs))
        for dis, grp in blocks:
            parts.append(f"<h3>{html.escape(dis or '')} | {html.escape(grp or '')}</h3>"
                         "<table><tr><th>row</th>" + "".join(f"<th>{c}</th>" for c in cols)
                         + "<th>suspect</th><th>your check</th></tr>")
            for i, r in enumerate(t.rows):
                if (r.disease, r.group) != (dis, grp):
                    continue
                inf = r.dose_alignment == "inferred"
                cls = ("s" if r.dose_suspect else "i") if inf else "ctx"
                cells = "".join(f"<td>{html.escape(getattr(r, c) or '')}</td>" for c in cols)
                sus = "yes" if r.dose_suspect else ""
                parts.append(f"<tr class='{cls}'><td>{i + 1}</td>{cells}<td>{sus}</td>"
                             f"<td>{'&#9744;' if inf else ''}</td></tr>")
            parts.append("</table>")
        parts.append("</div></div>")
    parts.append("</body></html>")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(parts), encoding="utf-8")
    return len(found)


def source_summary(cfg: KBConfig) -> dict[str, Any]:
    """Counts over all transcribed BD_TG pages: rows, flags, red-flag blocks, hazard matches."""
    from kb.safety.red_flags import load_red_flags, match_red_flags

    folder = raw_page_dir(cfg, SOURCE_ID) / "transcribed"
    pages = [load_transcript(p) for p in sorted(folder.glob("p*.json"))]
    hazards, flags = load_hazards(), load_red_flags()
    rows = [(t, r) for t in pages for r in t.rows]
    unclear_cells = sum(1 for _, r in rows for v in r.model_dump().values() if v == UNCLEAR)
    diseases: dict[str, dict[str, Any]] = {}
    for t, r in rows:
        name = r.disease or "?"
        d = diseases.setdefault(name, {"rows": 0, "pages": set(),
                                       "red_flags": match_red_flags(name, flags, disease=True)})
        d["rows"] += 1
        d["pages"].add(t.printed_page)
    by_hazard: dict[str, dict[str, Any]] = {}
    hazard_rows = set()
    for i, (_, r) in enumerate(rows):
        for h in find_hazards(f"{r.drug} {r.dose or ''}", hazards):
            e = by_hazard.setdefault(h.id, {"kind": h.kind, "rows": 0})
            e["rows"] += 1
            hazard_rows.add(i)
    by_kind: dict[str, int] = {}
    for _, r in rows:
        kinds = {h.kind for h in find_hazards(f"{r.drug} {r.dose or ''}", hazards)}
        for k in kinds:
            by_kind[k] = by_kind.get(k, 0) + 1
    report = cfg.reports_dir / "bd_tg_ocr_disagreements.csv"
    with report.open(encoding="utf-8") as f:
        n_disagree = sum(1 for _ in csv.DictReader(f))
    blocked = sum(d["rows"] for d in diseases.values() if d["red_flags"])
    return {
        "pages": len(pages),
        "table_pages": sum(1 for t in pages if t.rows),
        "reference_only_pages": [t.pdf_page for t in pages if not t.display],
        "rows": len(rows),
        "diseases": len(diseases),
        "unclear_cells": unclear_cells,
        "rows_with_unclear": sum(1 for _, r in rows if UNCLEAR in r.model_dump().values()),
        "dose_inferred": sum(r.dose_alignment == "inferred" for _, r in rows),
        "dose_inferred_suspect": sum(r.dose_alignment == "inferred" and r.dose_suspect
                                     for _, r in rows),
        "dose_ambiguous": sum(r.dose_alignment == "ambiguous" for _, r in rows),
        "form_ambiguous": sum(r.form_alignment == "ambiguous" for _, r in rows),
        "route_ambiguous": sum(r.route_alignment == "ambiguous" for _, r in rows),
        "dose_suspect": sum(r.dose_suspect for _, r in rows),
        "route_conflict": sum(r.route_conflict for _, r in rows),
        "note_scope_block": sum(r.note_scope == "block" for _, r in rows),
        "ocr_disagreements": n_disagree,
        "rows_blocked_by_red_flags": blocked,
        "diseases_by_red_flag": {k: v for k, v in sorted(diseases.items()) if v["red_flags"]},
        "diseases_not_flagged": sorted(k for k, v in diseases.items() if not v["red_flags"]),
        "rows_with_hazard": len(hazard_rows),
        "hazard_rows_by_kind": by_kind,
        "hazard_rows_by_id": dict(sorted(by_hazard.items())),
    }


def main() -> None:
    """CLI: make reading crops, or validate a batch and run the OCR cross-check."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=["crops", "check", "review", "inferred", "summary"])
    ap.add_argument("--pages", default="1-71", help="e.g. 1-10")
    ap.add_argument("--out", help="crops: output folder (e.g. a scratch folder)")
    ap.add_argument("--config", default="kb/config/sources.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    pages = parse_pages(args.pages)
    if args.cmd == "crops":
        if not args.out:
            raise SystemExit("--out is required for crops")
        raw = raw_page_dir(cfg, SOURCE_ID)
        for n in pages:
            make_crops(raw / f"p{n:04d}.png", Path(args.out))
        print(f"crops for {len(pages)} pages -> {args.out}")
    elif args.cmd == "summary":
        summ = source_summary(cfg)
        for d in summ["diseases_by_red_flag"].values():
            d["pages"] = sorted(d["pages"])
        print(json.dumps(summ, indent=1, ensure_ascii=False))
    elif args.cmd == "check":
        print(json.dumps(batch_summary(cfg, pages), indent=1, ensure_ascii=False))
    elif args.cmd == "inferred":
        out = cfg.processed_dir / "review" / "bd_tg_inferred_doses.html"
        print(f"{write_inferred_review(cfg, pages, out)} inferred rows -> {out}")
    else:
        out = cfg.processed_dir / "review" / f"bd_tg_review_{args.pages.replace(',', '_')}.html"
        write_review(cfg, pages, out)
        print(f"review page -> {out}")


if __name__ == "__main__":
    main()

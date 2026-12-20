"""Verification samples for kb-verifier (CLAUDE.md: 10-20% random sample per extracted source).

BD_TG: the unit is one transcribed table row (one drug in one disease block), because each row
is what becomes a dose/contraindication entry. The sample is drawn with a fixed seed from all
displayable rows; for every sampled page, top/bottom half-page crops are saved so the verifier
can compare each field with the printed page image.

BD_TG re-check (`--changed`): after the final consistency pass, a stratified sample of the
changed rows listed in `kb/reports/BD_TG_changed_rows.csv` (strata: note text changed, cell text
changed, flags only), the fraction per stratum with a minimum per stratum.

AYUSH STGs: the unit is one parsed medicine-table row (`kb.extract.sources.ayush_stg`); the
verifier compares it with the page text (`p<NNNN>.txt`) and half-page renders of the PDF page.

Outputs:
- data/processed/kb/reports/<NAME>_sample.jsonl   one sampled item per line (fields + image
                                            paths). Ignored folder: it holds source text.
- data/processed/kb/verify/<SOURCE>/*.png    page crops for the sampled pages

Usage:
  python -m kb.verify BD_TG [--fraction 0.15] [--seed 20261129]
  python -m kb.verify BD_TG --changed kb/reports/BD_TG_changed_rows.csv --fraction 0.10
  python -m kb.verify AYUSH_STG_2017 [--fraction 0.15]
  python -m kb.verify MPBD --fraction 0.10   (also KOSHA, AFI, APB_BD_V4, APB_BD_V5, GRAYU_terms)
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path
from typing import Any

import pymupdf

from kb.config import KBConfig, load_config
from kb.extract.pdf_text import raw_page_dir, read_pages
from kb.extract.sources.bd_tg import SOURCE_ID as BD_TG
from kb.extract.sources.bd_tg import iter_kb_rows, make_crops
from kb.textnorm import translit_key

FIELDS = ["disease", "group", "drug", "part_used", "dosage_form", "dose", "route",
          "contraindication"]
FLAGS = ["dose_alignment", "dose_suspect", "note_scope", "route_conflict", "form_alignment",
         "route_alignment"]
CELL_FIELDS = {"dosage_form", "dose", "route", "drug", "part_used", "disease", "group"}
DEFAULT_SEED = 20261129
STG_SOURCES = ("AYUSH_STG_2017", "AYUSH_STG_metabolic", "AYUSH_STG_dermatological")
#: sources verified from their staged records against the raw source (file or page text)
STAGED_SOURCES = ("MPBD", "KOSHA", "AFI", "APB_BD_V4", "APB_BD_V5", "GRAYU_terms")


def raw_pointer(cfg: KBConfig, source: str, rec: dict[str, Any]) -> dict[str, Any]:
    """Where the verifier finds the raw source of one staged record."""
    refs = [s["raw_text_ref"] for s in rec.get("sources", [])]
    if source == "MPBD":
        return {"raw_file": (cfg.raw_dir / "mpbd" / "mpbd_plants.csv").as_posix(),
                "locator": refs, "how": "the CSV row whose source_url is the locator"}
    if source == "KOSHA":
        return {"raw_file": (cfg.raw_dir / "Bhaishajya-Kalpana-Kosha.json").as_posix(),
                "locator": refs, "how": "KOSHA#i = the i-th entry (0-based) of the JSON list"}
    if source == "GRAYU_terms":
        return {"raw_file": (cfg.raw_dir / "grayu" / "grayu_supplementary.docx").as_posix(),
                "locator": rec.get("ref") or refs,
                "how": "the docx is binary: compare the record with its raw table cells "
                       "(`raw_text`), copied from the docx by the ingest step"}
    folder = raw_page_dir(cfg, source)
    pages = sorted({int(r.split("/p")[-1]) for r in refs if "/p" in r})
    return {"page_text": [(folder / f"p{n:04d}.txt").as_posix() for n in pages],
            "locator": refs, "how": "the page text of the cited PDF pages"}


def sample_staged(cfg: KBConfig, source: str, fraction: float,
                  seed: int = DEFAULT_SEED) -> list[dict[str, Any]]:
    """Seeded random sample of staged records of one source, with raw-source pointers."""
    path = cfg.processed_dir / "staging" / f"{source}.jsonl"
    lines = [json.loads(line) for line in path.open(encoding="utf-8")]
    k = max(1, round(fraction * len(lines)))
    picked = sorted(random.Random(seed).sample(range(len(lines)), k))
    out = []
    for n, i in enumerate(picked, start=1):
        r = lines[i]
        rec = r.get("record", r)
        out.append({"sample_id": n, "line": i + 1, "kind": r.get("kind"), "record": rec,
                    "raw_text": r.get("raw_text"), "aux": r.get("aux"),
                    "flags": r.get("flags"), **raw_pointer(cfg, source, rec)})
    return out


def _bd_item(cfg: KBConfig, n: int, t: Any, r: Any, i: int, done: set[int],
             extra: dict[str, Any] | None = None) -> dict[str, Any]:
    crop_dir = cfg.processed_dir / "verify" / BD_TG
    raw = raw_page_dir(cfg, BD_TG)
    if t.pdf_page not in done:
        make_crops(raw / f"p{t.pdf_page:04d}.png", crop_dir)
        done.add(t.pdf_page)
    stem = f"p{t.pdf_page:04d}"
    return {
        "sample_id": n, "row_index": i, "pdf_page": t.pdf_page, "printed_page": t.printed_page,
        "images": [(crop_dir / f"{stem}{half}.png").as_posix() for half in "ab"],
        "ocr": (raw / f"{stem}.ocr.txt").as_posix(),
        "fields": {f: getattr(r, f) for f in FIELDS},
        "flags": {f: getattr(r, f) for f in FLAGS},
        "formulation_key": translit_key(r.drug),
        **(extra or {}),
    }


def sample_bd_tg(cfg: KBConfig, fraction: float = 0.15,
                 seed: int = DEFAULT_SEED) -> list[dict[str, Any]]:
    """Draw a seeded random sample of BD_TG rows and save crops of their pages."""
    rows = list(iter_kb_rows(cfg))
    k = max(1, round(fraction * len(rows)))
    picked = sorted(random.Random(seed).sample(range(len(rows)), k))
    done: set[int] = set()
    return [_bd_item(cfg, n, *rows[i], i, done) for n, i in enumerate(picked, start=1)]


def stratum(fields_changed: set[str]) -> str:
    """Stratum of a changed row: cell text (form/dose/route/...; checked first, the riskier
    change), note text, or flags only."""
    if fields_changed & CELL_FIELDS:
        return "cell_text"
    if "contraindication" in fields_changed:
        return "note_text"
    return "flags_only"


def sample_bd_tg_changed(cfg: KBConfig, changed_csv: Path, fraction: float = 0.10,
                         seed: int = DEFAULT_SEED, minimum: int = 8) -> list[dict[str, Any]]:
    """Stratified seeded sample of the rows changed by the consistency pass."""
    with changed_csv.open(encoding="utf-8") as f:
        changed = {(int(r["pdf_page"]), int(r["row"])): set(r["fields_changed"].split(";"))
                   for r in csv.DictReader(f)}
    rows = []
    for t, r in iter_kb_rows(cfg):
        idx = t.rows.index(r)
        if (t.pdf_page, idx) in changed:
            rows.append((t, r, idx, changed[(t.pdf_page, idx)]))
    rng = random.Random(seed)
    by: dict[str, list[int]] = {}
    for i, (_, _, _, fc) in enumerate(rows):
        by.setdefault(stratum(fc), []).append(i)
    picked = []
    for name in sorted(by):
        members = by[name]
        k = min(len(members), max(minimum, round(fraction * len(members))))
        picked += [(name, i) for i in rng.sample(members, k)]
    picked.sort(key=lambda p: p[1])
    done: set[int] = set()
    out = []
    for n, (name, i) in enumerate(picked, start=1):
        t, r, idx, fc = rows[i]
        out.append(_bd_item(cfg, n, t, r, idx, done,
                            {"stratum": name, "fields_changed": sorted(fc)}))
    return out


def render_halves(pdf: Path, pdf_page: int, out_dir: Path, dpi: int = 150) -> list[Path]:
    """Top and bottom half of one PDF page as PNG (6% overlap), for the verifier."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [out_dir / f"p{pdf_page:04d}{h}.png" for h in "ab"]
    if all(p.exists() for p in paths):
        return paths
    with pymupdf.open(pdf) as doc:
        page = doc[pdf_page - 1]
        r = page.rect
        mid, ov = r.height / 2, r.height * 0.06
        for p, clip in zip(paths, (pymupdf.Rect(r.x0, r.y0, r.x1, mid + ov),
                                   pymupdf.Rect(r.x0, mid - ov, r.x1, r.y1)), strict=True):
            page.get_pixmap(dpi=dpi, clip=clip).save(p)
    return paths


def sample_stg(cfg: KBConfig, source: str, fraction: float = 0.15,
               seed: int = DEFAULT_SEED) -> list[dict[str, Any]]:
    """Seeded random sample of parsed STG rows, with page text paths and page renders."""
    from kb.extract.route_rule import load_route_rule
    from kb.extract.sources.ayush_stg import (
        HEADING_LEVEL_SOURCES,
        dose_text,
        parse_pdf,
        route_and_basis,
    )

    raw = raw_page_dir(cfg, source)
    printed = {p.pdf_page: p.printed_page for p in read_pages(raw)}
    pdf = cfg.source(source).path
    res = parse_pdf(pdf, printed, heading_levels=source in HEADING_LEVEL_SOURCES)
    rule = load_route_rule()
    k = max(1, round(fraction * len(res.rows)))
    picked = sorted(random.Random(seed).sample(range(len(res.rows)), k))
    crop_dir = cfg.processed_dir / "verify" / source
    out = []
    for n, i in enumerate(picked, start=1):
        r = res.rows[i]
        route, basis = route_and_basis(r, rule)
        out.append({
            "sample_id": n, "row_index": i, "pdf_page": r.pdf_page,
            "printed_page": r.printed_page,
            "page_text": (raw / f"p{r.pdf_page:04d}.txt").as_posix(),
            "images": [p.as_posix() for p in render_halves(pdf, r.pdf_page, crop_dir)],
            "chapter": r.chapter, "caption": r.caption, "care_level": r.care_level,
            "group": r.group,
            "fields": {k: c.text for k, c in r.cells.items()},
            "extra_columns": r.extra, "footnotes_dropped": r.cells["drug"].footnotes,
            "staged_dose_text": dose_text(r), "route": route, "route_basis": basis,
            "merged_wrapped_lines": r.merged_lines,
        })
    return out


def write_sample(cfg: KBConfig, name: str, items: list[dict[str, Any]]) -> Path:
    """Write the sample JSONL to the ignored folder: it repeats source rows and page text."""
    path = cfg.private_dir / f"{name}_sample.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    return path


def main() -> None:
    """CLI: draw the verification sample for one source."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("source", choices=[BD_TG, *STG_SOURCES, *STAGED_SOURCES])
    ap.add_argument("--fraction", type=float, default=None,
                    help="default 0.15 (0.10 with --changed)")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--changed", type=Path, help="BD_TG only: CSV of changed rows to re-check")
    ap.add_argument("--config", default="kb/config/sources.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.source == BD_TG and args.changed:
        items = sample_bd_tg_changed(cfg, args.changed, args.fraction or 0.10, args.seed)
        name = "BD_TG_recheck"
    elif args.source == BD_TG:
        items, name = sample_bd_tg(cfg, args.fraction or 0.15, args.seed), BD_TG
    elif args.source in STAGED_SOURCES:
        items = sample_staged(cfg, args.source, args.fraction or 0.15, args.seed)
        path = write_sample(cfg, args.source, items)
        print(f"{path}: {len(items)} records")
        return
    else:
        items, name = sample_stg(cfg, args.source, args.fraction or 0.15, args.seed), args.source
    path = write_sample(cfg, name, items)
    pages = sorted({i["pdf_page"] for i in items})
    print(f"{path}: {len(items)} rows from {len(pages)} pages {pages}")


if __name__ == "__main__":
    main()

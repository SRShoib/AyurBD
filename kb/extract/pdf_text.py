"""PDF -> per-page text files, printed page numbers, and OCR fallback for scanned pages.

For each PDF source, writes to `data/processed/kb/raw/<SOURCE>/`:
- `p0001.txt`        text layer of 1-based PDF page 1 (PyMuPDF, reading order)
- `p0001.png`        300-dpi render, only for pages that need OCR (little or no text layer)
- `p0001.ocr.txt`    Tesseract OCR of that render, when pytesseract + Tesseract are available
- `pages.csv`        pdf_page, printed_page, chars, needs_ocr, ocr_status

Printed page numbers: the source's `page_offset` from config when set (BD_TG is scanned, so
it has no text to read numbers from); otherwise detected from header/footer lines and chosen
per page by a vote over neighbouring pages, so front matter (roman numerals) and the body
(arabic) can have different offsets. Pages with no reliable number get an empty
printed_page and their records cite `page=None`.

Usage: python -m kb.extract.pdf_text [--sources BD_TG APB_BD_V4 ...] [--no-ocr]
"""

from __future__ import annotations

import argparse
import csv
import os
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import pymupdf

from backend.app.llm import load_dotenv
from kb.config import KBConfig, SourceSpec, load_config

MIN_CHARS = 30
DPI = 300
WINDOW = 10
EDGE_LINES = 4
_STANDALONE = re.compile(r"^\s*(\d{1,4})\s*$")
_LEAD = re.compile(r"^\s*(\d{1,4})\s*(?:\|\s*)?(?P<rest>\D.*)?$")
_TRAIL = re.compile(r"^(?P<rest>.*\D)?\s*(?:\|\s*)?(\d{1,4})\s*$")
_PAGE_WORD = re.compile(r"^\|?\s*p\s*a\s*g\s*e\s*$", re.I)


@dataclass
class PageInfo:
    """One PDF page: 1-based index, printed number, text size and OCR state."""

    pdf_page: int
    printed_page: int | None
    chars: int
    needs_ocr: bool
    ocr_status: str = ""


def _norm_running(line: str) -> str:
    return re.sub(r"[\d|\s]+", " ", line).strip().lower()


def page_number_candidates(lines: list[str], running: set[str]) -> set[int]:
    """Integers in the first/last lines that look like page numbers.

    A number counts when it stands alone, or sits at the start/end of a line whose rest is
    empty, '| P a g e', or a running header/footer (a line repeated on many pages).
    """
    edge = lines[:EDGE_LINES] + lines[-EDGE_LINES:]
    found: set[int] = set()
    for line in edge:
        m = _STANDALONE.match(line)
        if m:
            found.add(int(m[1]))
            continue
        for pat, num_group in ((_LEAD, 1), (_TRAIL, 2)):
            m = pat.match(line)
            if not m:
                continue
            rest = (m["rest"] or "").strip(" |\t")
            if not rest or _PAGE_WORD.match(rest) or _norm_running(rest) in running:
                found.add(int(m[num_group]))
    return {n for n in found if n > 0}


def running_lines(page_lines: list[list[str]], min_share: float = 0.2) -> set[str]:
    """Header/footer texts (digits removed) that repeat on at least `min_share` of pages."""
    counts: Counter[str] = Counter()
    for lines in page_lines:
        edge = lines[:EDGE_LINES] + lines[-EDGE_LINES:]
        counts.update({_norm_running(x) for x in edge if len(_norm_running(x)) > 3})
    need = max(3, int(min_share * len(page_lines)))
    return {t for t, c in counts.items() if c >= need}


def assign_printed_pages(cands: list[set[int]], window: int = WINDOW,
                         min_votes: int = 3) -> list[int | None]:
    """Choose a printed page per PDF page by voting on offsets in a window of pages.

    `cands[i]` are the candidate numbers on 1-based page i+1. Each candidate votes for the
    offset (number - pdf_page). A page takes its own best-supported offset, else the most-voted
    offset in its window, if that has at least `min_votes` votes and gives a number >= 1;
    otherwise it gets None.
    """
    offsets = [{c - (i + 1) for c in cs} for i, cs in enumerate(cands)]
    out: list[int | None] = []
    for i in range(len(cands)):
        votes: Counter[int] = Counter()
        for j in range(max(0, i - window), min(len(cands), i + window + 1)):
            votes.update(offsets[j])
        if not votes:
            out.append(None)
            continue
        # The page's own number wins when its offset is supported by the window (section
        # boundaries); otherwise the window majority fills in pages without a number.
        own = sorted(offsets[i], key=lambda o: -votes[o])
        off = own[0] if own and votes[own[0]] >= min_votes else votes.most_common(1)[0][0]
        n = votes[off]
        printed = i + 1 + off
        out.append(printed if n >= min_votes and printed >= 1 else None)
    return out


def _tesseract():
    try:
        import pytesseract
    except ImportError:
        return None
    cmd = os.environ.get("TESSERACT_CMD")
    if cmd:
        pytesseract.pytesseract.tesseract_cmd = cmd
    try:
        pytesseract.get_tesseract_version()
    except Exception:  # noqa: BLE001 - any failure means "OCR not available"
        return None
    return pytesseract


def extract_pdf(spec: SourceSpec, out_dir: Path, ocr: bool = True,
                min_chars: int = MIN_CHARS, dpi: int = DPI) -> list[PageInfo]:
    """Write per-page text (and renders/OCR for scanned pages) for one PDF; return page info."""
    out_dir.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open(spec.path)
    texts = [page.get_text(sort=True) for page in doc]
    page_lines = [[ln.strip() for ln in t.splitlines() if ln.strip()] for t in texts]
    if spec.page_offset is not None:
        printed = [i + 1 + spec.page_offset for i in range(len(texts))]
    else:
        running = running_lines(page_lines)
        printed = assign_printed_pages([page_number_candidates(ls, running)
                                        for ls in page_lines])
    tess = _tesseract() if ocr else None
    infos: list[PageInfo] = []
    for i, (page, text) in enumerate(zip(doc, texts, strict=True)):
        n = i + 1
        (out_dir / f"p{n:04d}.txt").write_text(text, encoding="utf-8")
        chars = len(text.strip())
        info = PageInfo(n, printed[i], chars, chars < min_chars)
        if info.needs_ocr:
            png = out_dir / f"p{n:04d}.png"
            if not png.exists():
                page.get_pixmap(dpi=dpi).save(png)
            ocr_txt = out_dir / f"p{n:04d}.ocr.txt"
            if ocr_txt.exists():
                info.ocr_status = "done"
            elif tess is None:
                info.ocr_status = "ocr_unavailable" if ocr else "skipped"
            else:
                ocr_txt.write_text(tess.image_to_string(str(png), config="--psm 6"),
                                   encoding="utf-8")
                info.ocr_status = "done"
        infos.append(info)
    with (out_dir / "pages.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["pdf_page", "printed_page", "chars", "needs_ocr", "ocr_status"])
        for p in infos:
            w.writerow([p.pdf_page, p.printed_page or "", p.chars, int(p.needs_ocr),
                        p.ocr_status])
    return infos


def read_pages(raw_dir: Path) -> list[PageInfo]:
    """Read `pages.csv` written by `extract_pdf`."""
    with (raw_dir / "pages.csv").open(encoding="utf-8") as f:
        return [PageInfo(int(r["pdf_page"]),
                         int(r["printed_page"]) if r["printed_page"] else None,
                         int(r["chars"]), r["needs_ocr"] == "1", r["ocr_status"])
                for r in csv.DictReader(f)]


def raw_page_dir(cfg: KBConfig, source_id: str) -> Path:
    """Folder holding the per-page text of a PDF source."""
    return cfg.processed_dir / "raw" / source_id


def main() -> None:
    """CLI: extract page text for the chosen (default: all) PDF sources."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="kb/config/sources.yaml")
    ap.add_argument("--sources", nargs="*", help="source ids (default: every pdf source)")
    ap.add_argument("--no-ocr", action="store_true")
    args = ap.parse_args()
    load_dotenv()  # TESSERACT_CMD may be set in .env
    cfg = load_config(args.config)
    ids = args.sources or [s for s, spec in cfg.sources.items() if spec.kind == "pdf"]
    for sid in ids:
        infos = extract_pdf(cfg.source(sid), raw_page_dir(cfg, sid), ocr=not args.no_ocr)
        numbered = sum(p.printed_page is not None for p in infos)
        ocr = Counter(p.ocr_status for p in infos if p.needs_ocr)
        print(f"{sid}: {len(infos)} pages, {numbered} with printed page, "
              f"{sum(p.needs_ocr for p in infos)} need OCR {dict(ocr)}")


if __name__ == "__main__":
    main()

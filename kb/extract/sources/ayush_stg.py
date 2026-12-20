"""Ayurvedic Standard Treatment Guidelines (Ministry of AYUSH) -> staged records, by rules.

The STGs have a text layer. Medicine tables are ruled tables under a caption such as
"Table 1.3: Medicines at level 1 for Vataja Kasa", with columns Drugs / Dosage form / Dose /
Time of administration / Duration / Anupana (order and extra columns vary). The parser:

1. finds tables with PyMuPDF `find_tables()` (cell boxes only);
2. rebuilds each cell's text from the characters inside the cell box; superscript digit runs
   (small font) are footnote markers: left out of the text and kept in `aux.footnotes`;
3. ties each table to the nearest caption above it; a table with no header row continues the
   previous medicine table (columns matched by x-position); only medicine captions are kept;
4. reads the care level from the caption ("at level N"; none for e.g. "Medicines for Dengue");
5. verifies every cell twice: its text must be on the page (`check_value`), and its characters
   must equal those of PyMuPDF's own cell extraction (whitespace and footnotes aside). Rows with
   a cell that fails either check, or without a drug name, are not staged (parse report).

Records: one Disease per chapter (running page header, e.g. "KASA (COUGH)": Ayurvedic name +
English name in brackets); one Formulation per drug name (translit_key), with one dose and one
anupana entry per (chapter, page, text): `SourcedText.care_level` = the caption level. The
tables have no route column: `route` is the printed one where the source prints it (a drug
column headed "Orally", a sub-heading such as "Drugs for external application", a caption
"Medicines used for Yoni ...", a cell "For External Application"; route_basis "source"),
else "oral" by the researcher rule in `kb/config/route_rules.yaml` (route_basis "rule"),
else None. Sub-heading rows (one merged cell) become the rows' `group`; a row with no drug,
form or dose is a wrapped line split off by find_tables and is appended to the row above (same
table only). Indian source: `in_bd_official` is False.

Usage: python -m kb.extract.sources.ayush_stg [--source AYUSH_STG_2017]
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pymupdf

from kb.config import KBConfig, load_config
from kb.extract.llm_structurer import check_value
from kb.extract.pdf_text import raw_page_dir, read_pages
from kb.extract.route_rule import RouteRule, load_route_rule
from kb.extract.sources.bd_tg_records import dosage_type
from kb.registry import IdRegistry
from kb.safety.hazards import Hazard, find_hazards, load_hazards
from kb.safety.red_flags import load_red_flags, match_red_flags
from kb.schema import Disease, Formulation, SourcedText, SourceRef
from kb.staging import Staged, write_staged
from kb.textnorm import clean_spaces, translit_key

SUPERSCRIPT_MAX_SIZE = 8.5
HAZARD_FLAGS = ("toxic", "heavy_metal", "practitioner_only", "dose_dependent")
EMPTY = {"-", "–", "--", "*"}  # "*": a mark pointing to a note under the table
#: books whose captions carry no care level: the level comes from "At Level N" headings
HEADING_LEVEL_SOURCES = frozenset({"AYUSH_STG_metabolic", "AYUSH_STG_dermatological"})

CAPTION = re.compile(r"^Table\s+(\d+)(?:\s*\.\s*(\d+))?\s*:\s*\.?\s*(.*)$", re.S | re.I)
#: 'Table No: 10 List ...', 'Table No.7: ...', 'Table no. 11: ...' -> 'Table 10: ...'
_CAPTION_NO = re.compile(r"^Table\s+No\.?\s*:?\s*(\d+(?:\s*\.\s*\d+)?)\s*:?\s*", re.I)


def caption_match(text: str) -> re.Match[str] | None:
    """Match a caption line (groups: number, sub-number, title); the printed text is kept
    elsewhere, only the 'Table No: N' variants are normalised for matching."""
    return CAPTION.match(_CAPTION_NO.sub(r"Table \1: ", text))
#: captions of tables that are not medicine lists even if they name drugs and doses
NON_MEDICINE_CAPTION = re.compile(
    r"panchakarma|procedure|\bbasti\b|kriya ?kalpa|kriyakalpa|\bdiet|ahara|vihara|\byoga\b|"
    r"pathya|shodhana|nasyas|tarpana|anjana|dhumapana|siramokshana|diagnos|investigation|"
    r"classification|clinical|lakshana|types of|features|abbreviation|glossary", re.I)
LEVEL = re.compile(r"\blevel[\s-]*([123])\b", re.I)
#: a section heading that sets the care level ("At Level 2: (CHC/Small hospitals ...)")
LEVEL_HEADING = re.compile(r"^\s*(?:at\s+)?level[\s-]*([123])\s*[:\-–]", re.I)
SERIAL = re.compile(r"^(s\.?\s?no\.?|sl\.?\s?no\.?|sr\.?\s?no\.?|s\.?\s?n\.?|no\.?)$")
#: header cell text (lower case, single spaces) -> field
HEADER_FIELDS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"^(name of (the )?)?(drugs?|formulations?|compound ?/? ?formulations?|"
                r"single drugs?|rasayanas?|medicines?|medications?|common medications?|"
                r"common medicines?)( name)?$"), "drug"),
    (re.compile(r"^(dosage ?form|dose ?form|dosage|form)$"), "dosage_form"),
    (re.compile(r"^(dose|dosage)( ?\(per day\)| ?/ ?day)?$"), "dose"),
    (re.compile(r"^time( of administration)?( / retention time)?$"), "time"),
    (re.compile(r"^durations?( and frequency)?$"), "duration"),
    (re.compile(r"^(anupaa?na|adjuvants?|vehicle)( ?/ ?(anupaa?na|adjuvants?))?$"), "anupana"),
]
#: a first header cell that names a route instead of "Drugs" (kept as the table's route)
ROUTE_HEADER = re.compile(r"^(orally|oral|externally|external(ly)? use|local(ly)?"
                          r"( application)?|topical(ly)?)$")
#: a full-width sub-heading row that prints a route for the rows under it
ROUTE_SUBHEADING = re.compile(r"^(drugs\s+)?for\s+.*\b(local|external|internal|gargl\w*|oral)"
                              r"\b|^(internal|external)\s+(medications?|use|applications?)\b|"
                              r"^([a-z]\.\s*)?bahi[r]?\s*parimarjana", re.I)
#: a caption naming the mode of use: "Medicines used for Yoni Prakshalana in Shweta Pradara"
CAPTION_ROUTE = re.compile(r"medicines\s+used\s+(?:for|as)\s+(.+?)\s+in\s", re.I)
#: a cell of the row that prints a route ("For External Application", "Can be used for Basti")
CELL_ROUTE = re.compile(r"external\s+(application|use)|local\s+application|for\s+external|"
                        r"\bfor\s+head\b|\bbasti\b|\bnasya\b|\bgargl|\bnostrils?\b|"
                        r"\babhyanga\b|\bscalp\b|retention\s+in\s+(the\s+)?mouth|"
                        r"\bpratisarana\b|\bsprinkle|eye\s+drops?|ear\s+drops?|"
                        r"\bext\.?\s+(application|use)\b|\bE/A\b|\bapply\s+on\b|"
                        r"\bfor\s+oral\b|\boral\s+administration\b", re.I)
#: timing printed in a row (oral use); contradicts an external route printed for the row
MEAL_TIMING = re.compile(r"\b(before|after)\s+(meals?|food)\b|empty\s+stomach", re.I)
FIELDS = ("drug", "dosage_form", "dose", "time", "duration", "anupana")
Box = tuple[float, float, float, float]


@dataclass
class Cell:
    """One table cell: text without footnote markers, the markers, and PyMuPDF's own text."""

    text: str
    footnotes: list[str]
    plain: str


@dataclass
class StgRow:
    """One medicine-table row with its caption context."""

    pdf_page: int
    printed_page: int | None
    chapter: str
    caption: str
    table_no: str
    care_level: int | None
    cells: dict[str, Cell]
    extra: dict[str, str] = field(default_factory=dict)
    route: str | None = None
    group: str | None = None
    merged_lines: int = 0
    level_basis: str | None = None
    dose_label: str | None = None
    filled: list[str] = field(default_factory=list)
    manual: bool = False  # from a hand transcript (kb.extract.sources.stg_manual)

    def get(self, name: str) -> str | None:
        """Cell text of a field, None if absent or empty ('-' counts as empty)."""
        c = self.cells.get(name)
        if c is None:
            return None
        t = c.text.strip()
        return None if not t or t in EMPTY else t


@dataclass
class ParseResult:
    """Accepted rows plus everything that was skipped or failed a check."""

    rows: list[StgRow] = field(default_factory=list)
    rejected: list[dict[str, Any]] = field(default_factory=list)
    skipped_tables: list[dict[str, Any]] = field(default_factory=list)
    captions: list[dict[str, Any]] = field(default_factory=list)
    subheadings: list[dict[str, Any]] = field(default_factory=list)
    checks: Counter[str] = field(default_factory=Counter)


@dataclass(frozen=True)
class Char:
    """One character on the page with its box and font size."""

    c: str
    x0: float
    y0: float
    x1: float
    y1: float
    size: float

    @property
    def cx(self) -> float:
        """Horizontal centre."""
        return (self.x0 + self.x1) / 2

    @property
    def cy(self) -> float:
        """Vertical centre."""
        return (self.y0 + self.y1) / 2

    @property
    def small(self) -> bool:
        """Superscript-size character."""
        return self.size <= SUPERSCRIPT_MAX_SIZE


@dataclass
class Columns:
    """Column x-ranges of a medicine table (from its header row), the table-level route
    (header 'Orally') and the current sub-heading (group, and route if it prints one)."""

    ranges: list[tuple[float, float, str]]
    route: str | None = None
    group: str | None = None
    group_route: str | None = None
    page: int = 0
    chapter: str = ""
    labels: dict[str, str] = field(default_factory=dict)

    shift: float = 0.0

    def lines_up(self, bbox: Box, cells: list[Box | None]) -> bool:
        """Can a headerless table continue this one? Either the same inner column boundaries
        after a horizontal shift (odd/even page margins; 8 pt tolerance), or the same left
        edge (10 pt) and at least 80% of the width. Narrow tables in the other text column
        fail both. Sets `shift` for `field_at`."""
        x0, x1 = self.ranges[0][0], self.ranges[-1][1]
        boxes = [b for b in cells if b is not None]
        if len(boxes) == len(self.ranges):
            shift = boxes[0][0] - x0
            inner = [b[0] - shift for b in boxes[1:]]
            if all(abs(a - r[0]) <= 8 for a, r in zip(inner, self.ranges[1:], strict=True)):
                self.shift = shift
                return True
        self.shift = 0.0
        return abs(bbox[0] - x0) <= 10 and (bbox[2] - bbox[0]) >= 0.8 * (x1 - x0)

    def field_for(self, box: Box) -> str:
        """Field of a cell: a cell covering more than half of two or more columns (a merged
        cell such as 'For External Application' across Dose..Anupana) goes to the first
        column it covers; otherwise the column at its centre."""
        x0, x1 = box[0] - self.shift, box[2] - self.shift
        covered = [name for a, b, name in self.ranges
                   if b > a and (min(x1, b) - max(x0, a)) > 0.5 * (b - a)]
        if len(covered) >= 2:
            return covered[0]
        return self.field_at((box[0] + box[2]) / 2)

    def field_at(self, x: float) -> str:
        """The field whose header range holds x (nearest range if none does)."""
        x -= self.shift
        for x0, x1, name in self.ranges:
            if x0 <= x <= x1:
                return name
        return min(self.ranges, key=lambda r: min(abs(x - r[0]), abs(x - r[1])))[2]


def page_chars(page: pymupdf.Page) -> list[Char]:
    """All characters of a page (rawdict), with the font size of their span. A character
    printed twice at (almost) the same place (fake bold by overprinting) is kept once."""
    out: list[Char] = []
    seen: set[tuple[str, int, int]] = set()
    for b in page.get_text("rawdict")["blocks"]:
        for line in b.get("lines", []):
            for s in line["spans"]:
                for ch in s["chars"]:
                    c = Char(ch["c"], *ch["bbox"], s["size"])
                    key = (c.c, round(c.x0), round(c.y0))
                    if not c.c.isspace() and key in seen:
                        continue
                    seen.add(key)
                    out.append(c)
    return out


def _in(ch: Char, box: Box) -> bool:
    return box[0] <= ch.cx <= box[2] and box[1] <= ch.cy <= box[3]


def _line_text(line: list[Char]) -> tuple[str, list[str]]:
    line.sort(key=lambda c: c.x0)
    keep: list[Char] = []
    notes: list[str] = []
    run = ""
    for ch in line:
        if ch.small and ch.c.isdigit():
            run += ch.c
            continue
        if run:
            notes.append(run)
            run = ""
        keep.append(ch)
    if run:
        notes.append(run)
    text, prev = "", None
    for ch in keep:
        if prev is not None and not ch.c.isspace() and not prev.c.isspace() \
                and ch.x0 - prev.x1 > 0.2 * max(ch.size, prev.size):
            text += " "
        text += ch.c
        prev = ch
    return text, notes


def join_chars(chars: list[Char]) -> tuple[str, list[str]]:
    """Characters -> (text, footnote markers).

    Lines are grouped by y among normal-size characters; small characters join the nearest
    line. A run of small digits is a footnote marker: left out of the text and returned
    separately. Other small text (e.g. 'th' in '15th') stays in the text.
    """
    lines: list[list[Char]] = []
    for ch in sorted((c for c in chars if not c.small), key=lambda c: (c.cy, c.x0)):
        if lines and abs(ch.cy - lines[-1][0].cy) <= 3:
            lines[-1].append(ch)
        else:
            lines.append([ch])
    for ch in (c for c in chars if c.small):
        if lines:
            min(lines, key=lambda ln: abs(ln[0].cy - ch.cy)).append(ch)
        else:
            lines.append([ch])
    texts, notes = [], []
    for line in lines:
        t, n = _line_text(line)
        texts.append(t)
        notes += n
    return clean_spaces(" ".join(texts)), notes


def cell_from_chars(chars: list[Char], box: Box | None, plain: str | None) -> Cell:
    """Rebuild one cell from the characters inside its box."""
    if box is None:
        return Cell("", [], plain or "")
    text, notes = join_chars([c for c in chars if _in(c, box)])
    return Cell(text, notes, plain or "")


def same_characters(cell: Cell) -> bool:
    """Second-method check: our text + footnotes has the same characters as PyMuPDF's
    cell text (whitespace ignored; order may differ where a cell wraps)."""
    ours = re.sub(r"\s", "", cell.text + "".join(cell.footnotes))
    theirs = re.sub(r"\s", "", cell.plain)
    return sorted(ours) == sorted(theirs)


def header_columns(cells: list[Cell], boxes: list[Box | None]) -> Columns | None:
    """Columns of a medicine header row; None if the row is not one. A first column headed
    by a route word ('Orally') is the drug column and its header is kept as the route."""
    ranges: list[tuple[float, float, str]] = []
    used: set[str] = set()
    route = None
    for cell, box in zip(cells, boxes, strict=True):
        if box is None:
            continue
        key = clean_spaces(cell.text).lower()
        name = "extra:" + clean_spaces(cell.text)
        named = [r for r in ranges if r[2] not in ("serial", "blank")]
        if not key:
            name = "blank"
        elif not named and SERIAL.match(key):
            name = "serial"
        elif not named and ROUTE_HEADER.match(key):
            name, route = "drug", clean_spaces(cell.text)
        else:
            for pat, fname in HEADER_FIELDS:
                if pat.match(key) and fname not in used:
                    name = fname
                    break
        used.add(name)
        ranges.append((box[0], box[2], name))
    named = [r for r in ranges if r[2] not in ("serial", "blank")]
    if not named or named[0][2] != "drug" or "dose" not in used:
        return None
    # a blank header cell continues the named column before it (split headers)
    fixed, last = [], "serial"
    for a, b, name in ranges:
        if name == "blank":
            name = last
        fixed.append((a, b, name))
        last = name
    labels = {name: clean_spaces(c.text) for c, (_, _, name) in
              zip([c for c, b in zip(cells, boxes, strict=True) if b is not None], fixed,
                  strict=True) if name in FIELDS}
    return Columns(fixed, route, labels=labels)


def chapter_of(chars: list[Char], page_height: float) -> str | None:
    """The running chapter title at the top of the page (e.g. 'KASA (COUGH)')."""
    text, _ = join_chars([c for c in chars if c.y1 < page_height * 0.08])
    text = re.sub(r"AYURVEDIC STANDARD TREATMENT GUIDELINES|\b\d+\b", "", text)
    return clean_spaces(text) or None


def chapter_title(chars: list[Char], page_height: float) -> str | None:
    """A chapter's first page has no running header but prints its title large (17-30 pt)
    near the top, e.g. 'VATARAKTA (GOUT)'."""
    big = [c for c in chars if 17 <= c.size < 30 and c.y1 < page_height * 0.2]
    text, _ = join_chars(big)
    text = clean_spaces(re.sub(r"\bINTRODUCTION\b", "", text))
    return text or None


TOC_LINE = re.compile(r"^\s*(\d+)\s*\.?\s+([A-Za-z][A-Za-z ,()/'\-]+?)\s+(\d+)\s*$")


def toc_chapters(doc: pymupdf.Document, printed: dict[int, int | None]
                 ) -> dict[int, str]:
    """pdf page -> chapter, from a 'TABLE OF CONTENTS' page listing numbered chapters with
    their printed start pages; body pages are those from the last pdf page printed '1'."""
    chapters: list[tuple[int, str]] = []
    for page in doc:
        text = page.get_text()
        if "CONTENTS" not in text.upper():
            continue
        for line in text.splitlines():
            m = TOC_LINE.match(line)
            if m:
                chapters.append((int(m.group(3)), clean_spaces(m.group(2))))
        if chapters:
            break
    ones = [n for n, pp in printed.items() if pp == 1]
    if not chapters or not ones:
        return {}
    body_start = max(ones)
    out = {}
    for n, pp in printed.items():
        if n >= body_start and pp is not None:
            names = [name for start, name in sorted(chapters) if start <= pp]
            if names:
                out[n] = names[-1]
    return out


def disease_names(chapter: str) -> tuple[str | None, str]:
    """'KASA (COUGH)' -> ('Kasa', 'Cough'); a title without brackets -> (None, title)."""
    m = re.match(r"^(.*?)\s*\((.+)\)\s*$", chapter)
    if m:
        return m.group(1).strip().title(), m.group(2).strip().title()
    return None, chapter.strip().title()


def page_captions(page: pymupdf.Page, table_boxes: list[Box]) -> list[tuple[float, str]]:
    """(y, caption) for each caption line outside tables (the list of tables is a table).
    A caption continues on the next line of its block if that line has the same font size."""
    out = []
    lines = [(b_i, ln) for b_i, b in enumerate(page.get_text("dict")["blocks"])
             for ln in b.get("lines", [])]
    def text_of(line: dict[str, Any]) -> str:
        return clean_spaces("".join(s["text"] for s in line["spans"]
                                    if s["size"] > SUPERSCRIPT_MAX_SIZE))

    for i, (b_i, line) in enumerate(lines):
        t = text_of(line)
        m = caption_match(t)
        if not m:
            continue
        x0, y0, x1, y1 = line["bbox"]
        if any(bx[0] <= (x0 + x1) / 2 <= bx[2] and bx[1] <= (y0 + y1) / 2 <= bx[3]
               for bx in table_boxes):
            continue
        size = line["spans"][0]["size"]
        if i + 1 < len(lines):
            nb, nxt = lines[i + 1]
            nt = text_of(nxt)
            short = len(m.group(3).strip(" .:")) < 3  # 'Table 7:' with the title on the next line
            same = nb == b_i and abs(nxt["spans"][0]["size"] - size) < 0.1 \
                and nxt["bbox"][1] - y1 < size
            nx0, ny0, nx1, ny1 = nxt["bbox"]
            in_table = any(bx[0] <= (nx0 + nx1) / 2 <= bx[2] and bx[1] <= (ny0 + ny1) / 2 <= bx[3]
                           for bx in table_boxes)
            if nt and not in_table and not caption_match(nt) and (short or same):
                t = f"{t} {nt}"
        out.append((y0, t))
    return out


def heading_above(lines: list[tuple[float, float, str]]) -> list[str]:
    """The lines directly above a table: the last run of lines with gaps under 6 pt (a
    centred sub-heading), not a note paragraph printed further up."""
    lines = sorted(lines)
    run: list[tuple[float, float, str]] = []
    for ln in lines:
        if run and ln[0] - run[-1][1] > 6:
            run = []
        run.append(ln)
    return [t for _, _, t in run]


def text_lines(page: pymupdf.Page, table_boxes: list[Box]) -> list[tuple[float, float, str]]:
    """(y0, y1, text) of every text line outside the tables."""
    out = []
    for b in page.get_text("dict")["blocks"]:
        for line in b.get("lines", []):
            t = clean_spaces("".join(s["text"] for s in line["spans"]))
            x0, y0, x1, y1 = line["bbox"]
            if t and not any(bx[0] <= (x0 + x1) / 2 <= bx[2] and bx[1] <= (y0 + y1) / 2 <= bx[3]
                             for bx in table_boxes):
                out.append((y0, y1, t))
    return out


def parse_pdf(pdf: Path, printed: dict[int, int | None],
              heading_levels: bool = False) -> ParseResult:
    """Parse every medicine table of one STG PDF (pages are 1-based PDF indices).

    `heading_levels`: when a caption names no level, take it from the last "At Level N"
    section heading of the chapter (books whose captions carry no level)."""
    res = ParseResult()
    caption: tuple[str, str, int | None, bool] | None = None  # (text, no, level, is_medicine)
    columns: Columns | None = None
    chapter = ""
    heading_level: int | None = None
    with pymupdf.open(pdf) as doc:
        toc = toc_chapters(doc, printed)
        for idx, page in enumerate(doc):
            n = idx + 1
            chars = page_chars(page)
            if not chars:
                continue
            new = (chapter_of(chars, page.rect.height) or chapter_title(chars, page.rect.height)
                   or toc.get(n))
            if new and new != chapter:
                heading_level = None
            chapter = new or chapter
            text = page.get_text()
            tables = page.find_tables().tables
            boxes = [t.bbox for t in tables]
            h = page.rect.height  # running header/footer bands are never headings
            lines = [ln for ln in text_lines(page, boxes)
                     if ln[0] >= 0.08 * h and ln[1] <= 0.92 * h]
            events: list[tuple[float, str, Any]] = [
                (y, "caption", t) for y, t in page_captions(page, boxes)]
            events += [(y0, "level", int(m.group(1))) for y0, _, t in lines
                       if heading_levels and (m := LEVEL_HEADING.match(t))]
            events += [(t.bbox[1], "table", t) for t in tables]
            prev_bottom: float | None = None
            cap_y: float | None = 0.0  # text above the first table may be a heading
            for y, kind, obj in sorted(events, key=lambda e: e[0]):
                if kind == "level":
                    heading_level = obj
                    continue
                if kind == "caption":
                    m = caption_match(obj)
                    assert m is not None
                    title = m.group(3)
                    lv = LEVEL.search(title)
                    no = f"{m.group(1)}.{m.group(2)}" if m.group(2) else m.group(1)
                    caption = (obj, no, int(lv.group(1)) if lv else None,
                               not NON_MEDICINE_CAPTION.search(title))
                    columns = None
                    prev_bottom = None
                    cap_y = y + 1
                    res.captions.append({"pdf_page": n, "caption": obj,
                                         "medicine": caption[3], "level": caption[2],
                                         "tables": 0, "rows": 0})
                    continue
                top = prev_bottom if prev_bottom is not None else cap_y
                between = heading_above([(y0, y1, t) for y0, y1, t in lines
                                         if top is not None and top <= y0 and y1 <= y])
                level = (caption[2] if caption and caption[2] is not None
                         else heading_level if heading_levels else None)
                basis = ("caption" if caption and caption[2] is not None
                         else "heading" if level is not None else None)
                columns = _table(res, obj, chars, text, n, printed.get(n), chapter, caption,
                                 columns, level, basis, " ".join(between)) or columns
                prev_bottom = obj.bbox[3]
    return res


def _row_cells(chars: list[Char], table: Any, plain: list[list[str | None]], r_i: int,
               cols: Columns, page_text: str, checks: Counter[str]
               ) -> tuple[dict[str, Cell], list[str], dict[str, Box]]:
    parts: dict[str, list[Cell]] = {}
    bad: list[str] = []
    boxes: dict[str, Box] = {}
    for c_i, box in enumerate(table.rows[r_i].cells):
        if box is None:
            continue
        p = plain[r_i][c_i] if c_i < len(plain[r_i]) else ""
        cell = cell_from_chars(chars, box, p)
        row_cells = table.rows[r_i].cells
        merged = c_i + 1 < len(row_cells) and row_cells[c_i + 1] is None  # spans the next one
        name = cols.field_for(box) if merged else cols.field_at((box[0] + box[2]) / 2)
        if cell.text:
            status, detail = check_value(cell.text, page_text)
            checks[f"page_text_{status}"] += 1
            if status == "rejected":
                bad.append(f"{name}: {detail}")
            same = same_characters(cell)
            checks["find_tables_same" if same else "find_tables_differs"] += 1
            if not same:
                bad.append(f"{name}: differs from find_tables text {cell.plain!r}")
        parts.setdefault(name, []).append(cell)
        boxes.setdefault(name, box)
    cells = {k: Cell(clean_spaces(" ".join(c.text for c in v if c.text)),
                     [f for c in v for f in c.footnotes], " ".join(c.plain or "" for c in v))
             for k, v in parts.items()}
    return cells, bad, boxes


def _table(res: ParseResult, table: Any, chars: list[Char], page_text: str,
           n: int, printed_page: int | None, chapter: str,
           caption: tuple[str, str, int | None, bool] | None,
           columns: Columns | None, level: int | None = None, level_basis: str | None = None,
           between: str = "") -> Columns | None:
    """Read one table into `res`; return the columns used (None if skipped).

    The header is the first row, or the second when the first is one full-width cell (a
    sub-heading such as 'INTERNAL MEDICATIONS'). `between`: text printed between this table
    and the previous table segment on the page; for a continuation it becomes the group."""
    plain = table.extract()
    first = [cell_from_chars(chars, b, None) for b in table.rows[0].cells]
    hdr = header_columns(first, table.rows[0].cells)
    pre_heading = None
    if hdr is None and len(table.rows) > 1 and \
            sum(1 for b in table.rows[0].cells if b is not None) == 1:
        second = [cell_from_chars(chars, b, None) for b in table.rows[1].cells]
        hdr = header_columns(second, table.rows[1].cells)
        if hdr is not None:
            pre_heading = clean_spaces(" ".join(c.text for c in first))
    body_from = 0 if hdr is None else (2 if pre_heading else 1)
    cols = hdr or columns
    if hdr is not None and columns is not None:  # repeated header, same caption: keep group
        hdr.group, hdr.group_route = columns.group, columns.group_route
    info = {"pdf_page": n, "caption": caption[0] if caption else None,
            "first_row": [c.text for c in first]}
    if caption is None or not caption[3]:
        res.skipped_tables.append({**info, "why": "not a medicine caption"})
        return None
    if cols is None:
        res.skipped_tables.append({**info, "why": "no medicine header and no previous "
                                                  "medicine table to continue"})
        return None
    if hdr is None and (n - cols.page > 1 or chapter != cols.chapter):
        res.skipped_tables.append({**info, "why": "headerless table not on the page after the "
                                                  "previous medicine table (or new chapter)"})
        return None
    if hdr is None and not cols.lines_up(table.bbox, table.rows[0].cells):
        res.skipped_tables.append({**info, "why": "headerless table does not line up with the "
                                                  "previous medicine table"})
        return None
    res.captions[-1]["tables"] += 1
    cols.page, cols.chapter = n, chapter
    if hdr is not None and columns is None:
        cols.group = cols.group_route = None
    limit = 250 if hdr is None else 80  # a new header table: only a short heading line
    heading = pre_heading or (between if 0 < len(between) <= limit else None)
    if heading:
        cols.group = heading
        cols.group_route = heading if ROUTE_SUBHEADING.match(heading) else None
        res.subheadings.append({"pdf_page": n, "caption": caption[0], "text": heading,
                                "route": cols.group_route})
    first_row_here = len(res.rows)
    above: dict[str, tuple[Box, Cell]] = {}
    for r_i in range(body_from, len(table.rows)):
        boxes = [b for b in table.rows[r_i].cells if b is not None]
        cells, bad, field_boxes = _row_cells(chars, table, plain, r_i, cols, page_text,
                                             res.checks)
        # a cell merged over several rows (e.g. form 'Gutika' for three drugs) has no box in
        # the rows it covers: those rows take its text; an empty cell is NOT filled
        y_mid = (table.rows[r_i].bbox[1] + table.rows[r_i].bbox[3]) / 2
        filled = []
        for name, (box, cell) in above.items():
            if name not in cells and box[3] >= y_mid and cell.text:
                cells[name] = Cell(cell.text, [], cell.plain)
                filled.append(name)
        for name, box in field_boxes.items():
            if name in FIELDS:
                above[name] = (box, cells[name])
        texts = [c.text for k, c in cells.items() if c.text and k != "serial"]
        all_texts = [c.text for c in cells.values() if c.text]
        if len(boxes) == 1 and len(all_texts) == 1:  # full-width sub-heading (any column)
            cols.group = all_texts[0]
            cols.group_route = all_texts[0] if ROUTE_SUBHEADING.match(all_texts[0]) else None
            res.subheadings.append({"pdf_page": n, "caption": caption[0], "text": all_texts[0],
                                    "route": cols.group_route})
            continue
        extra = {k[6:]: c.text for k, c in cells.items() if k.startswith("extra:") and c.text}
        cells = {k: c for k, c in cells.items()
                 if not k.startswith("extra:") and k not in ("serial", "blank")}
        row = StgRow(n, printed_page, chapter, caption[0], caption[1], level, cells, extra,
                     cols.group_route or cols.route or caption_route(caption[0]), cols.group,
                     dose_label=cols.labels.get("dose"),
                     level_basis=level_basis, filled=filled)
        if not texts:
            continue
        if not row.get("dosage_form") and not row.get("dose"):
            # no form and no dose: a wrapped line that find_tables split off (the tables have
            # no drawn rules); appended to the row above in the same table, else reported
            prev = res.rows[-1] if len(res.rows) > first_row_here else None
            if prev is not None and not bad:
                _append_line(prev, cells, extra)
                continue
            res.rejected.append({"pdf_page": n, "caption": caption[0],
                                 "why": "no dosage form and no dose, and no row above it in "
                                        "the same table (wrapped line across a page?)",
                                 "cells": {k: v.text for k, v in cells.items()}})
            continue
        if not row.get("drug"):
            res.rejected.append({"pdf_page": n, "caption": caption[0],
                                 "why": "row without a drug name",
                                 "cells": {k: v.text for k, v in cells.items()}})
            continue
        if bad:
            res.rejected.append({"pdf_page": n, "caption": caption[0], "why": bad,
                                 "cells": {k: v.text for k, v in cells.items()}})
            continue
        res.rows.append(row)
        res.captions[-1]["rows"] += 1
    return cols


def caption_route(caption: str) -> str | None:
    """The mode of use a caption prints ('Medicines used for Yoni Prakshalana in ...' ->
    'Yoni Prakshalana'), else None."""
    m = CAPTION_ROUTE.search(caption)
    return m.group(1).strip() if m else None


def row_route(row: StgRow) -> str | None:
    """The route for a row: the table/sub-heading/caption route, else a cell of the row that
    prints one (e.g. time cell 'For External Application'), verbatim; None if not printed."""
    if row.route:
        return row.route
    if cap := caption_route(row.caption):
        return cap
    for text in [*(c.text for k, c in row.cells.items() if k != "drug"), *row.extra.values(),
                 row.get("drug") or ""]:
        if CELL_ROUTE.search(text):
            return text
    return None


def route_conflict(row: StgRow, route: str | None) -> bool:
    """An external route printed for the row (caption, heading or cell) while the row's own
    time/anupana prints meal timing ('After meal/ thrice daily'): the printed route
    contradicts the entry, as in BD_TG (route then None, route_conflict True)."""
    from kb.safety.dose_display import route_kind

    if route_kind(route) != "external":
        return False
    return any(MEAL_TIMING.search(row.get(f) or "") for f in ("time", "anupana"))


def route_and_basis(row: StgRow, rule: RouteRule | None) -> tuple[str | None, str | None]:
    """(route, route_basis): the printed route ("source"); else the researcher oral rule
    ("rule", `kb/config/route_rules.yaml`); else (None, None). A printed route that
    contradicts the row (`route_conflict`) gives (None, None)."""
    printed = row_route(row)
    if printed:
        if route_conflict(row, printed):
            return None, None
        return printed, "source"
    if rule is not None and rule.applies(drug=row.get("drug") or "", form=row.get("dosage_form"),
                                         anupana=row.get("anupana"),
                                         headings=[row.group, row.caption],
                                         cells=[row.get("dose"), row.get("time"),
                                                row.get("duration")]):
        return rule.route, "rule"
    return None, None


def _append_line(prev: StgRow, cells: dict[str, Cell], extra: dict[str, str]) -> None:
    """A wrapped line that find_tables split into its own row: append it to the row above."""
    for k, c in cells.items():
        if c.text:
            old = prev.cells.get(k, Cell("", [], ""))
            prev.cells[k] = Cell(clean_spaces(f"{old.text} {c.text}"), old.footnotes + c.footnotes,
                                 f"{old.plain} {c.plain}")
    for k, v in extra.items():
        prev.extra[k] = clean_spaces(f"{prev.extra.get(k, '')} {v}")
    prev.merged_lines += 1


_RANGE = re.compile(r"(?<![\d.])(\d*\.\d+|\d+)\s*[-–]\s*(\d*\.\d+|\d+)")
_LETTER_DIGIT = re.compile(r"(?<![A-Za-z])[lIO]\d|\d[lO](?![A-Za-z])")


def misprint(dose: str | None) -> bool:
    """A dose that is visibly misprinted (user rule: keep verbatim, mark suspect): a range whose
    lower bound exceeds the upper ('5-2 gm'), or a letter in a number ('l0-15 ml')."""
    if not dose:
        return False
    if any(float(a) > float(b) for a, b in _RANGE.findall(dose)):
        return True
    return bool(_LETTER_DIGIT.search(dose))


DOSE_QUALIFIER = re.compile(r"per\s*day|/\s*day|daily", re.I)
#: a frequency of more than once a day (the amount is then per dose, not per day)
PER_DOSE_FREQUENCY = re.compile(
    r"\b(twice|thrice|bd|b\.d|bid|tds|t\.d\.s|tid|qid|qds)\b|"
    r"\b([2-4]|two|three|four)\s*times\b", re.I)


def per_day_conflict(row: StgRow) -> bool:
    """User decision 2026-11-30: the dose header says the amount is per day ('Dose (per day)')
    but the row prints a per-dose frequency ('twice a day', 'BD'): the daily total is unclear,
    so the dose is suspect. 'divided doses' agrees with a per-day amount."""
    if not (row.dose_label and DOSE_QUALIFIER.search(row.dose_label)):
        return False
    if "divided" in (row.get("dose") or "").lower():
        return False
    return any(PER_DOSE_FREQUENCY.search(row.get(f) or "") for f in ("dose", "time", "duration"))


def dose_text(row: StgRow) -> str | None:
    """The dose entry: dose, time and duration cells as printed, joined with '; ' (a row with
    no dose cell keeps its time/duration text, e.g. 'For External Application'). When the
    printed dose column header qualifies the amount ('Dose (per day)', 'Dose/ day'), the
    header is kept in front: 'Dose (per day): 250-500mg; Before meal; 30 days'."""
    if not any(row.get(f) for f in ("dose", "time", "duration")):
        return None
    text = "; ".join(v for v in (row.get("dose"), row.get("time"), row.get("duration")) if v)
    if row.get("dose") and row.dose_label and DOSE_QUALIFIER.search(row.dose_label):
        text = f"{row.dose_label}: {text}"
    return text


def build_stg(cfg: KBConfig, source_id: str, registry: IdRegistry,
              result: ParseResult | None = None) -> tuple[list[Staged], dict[str, Any]]:
    """Parse one STG (unless `result` is given) and build staged Disease/Formulation records."""
    raw = raw_page_dir(cfg, source_id)
    printed = {p.pdf_page: p.printed_page for p in read_pages(raw)}
    res = result or parse_pdf(cfg.source(source_id).path, printed,
                              heading_levels=source_id in HEADING_LEVEL_SOURCES)
    from kb.extract.sources.stg_manual import manual_rows

    res.rows = [r for r in res.rows if not r.manual] + manual_rows(cfg, source_id)
    hazards, flags, rule = load_hazards(), load_red_flags(), load_route_rule()

    diseases: OrderedDict[str, dict[str, Any]] = OrderedDict()
    forms: OrderedDict[str, list[StgRow]] = OrderedDict()
    row_disease: dict[int, str] = {}
    for r in res.rows:
        name, is_sub = disease_of(r, flags)
        d = diseases.setdefault(translit_key(name), {"name": name, "chapter": r.chapter,
                                                     "sub": is_sub, "pages": OrderedDict()})
        d["pages"].setdefault(r.printed_page, r.pdf_page)
        row_disease[id(r)] = translit_key(name)
        forms.setdefault(translit_key(r.get("drug") or ""), []).append(r)

    staged: list[Staged] = []
    disease_ids: dict[str, str] = {}
    for dkey, d in diseases.items():
        did = registry.get_or_create("disease", dkey)
        disease_ids[dkey] = did
        ayur, eng = (None, d["name"]) if d["sub"] else disease_names(d["name"])
        refs = [SourceRef(source_id=source_id, page=p, raw_text_ref=f"{source_id}/p{pdf:04d}")
                for p, pdf in d["pages"].items()]
        rf = match_red_flags(d["name"], flags, disease=True)
        staged.append(Staged("disease", Disease(id=did, name_ayurvedic=ayur, name_english=eng,
                                                red_flag=bool(rf), sources=refs),
                             raw_text=d["name"], aux={"red_flags": rf, "chapter": d["chapter"],
                                                      "from_caption_or_subheading": d["sub"]}))
    by_row = {rid: disease_ids[dk] for rid, dk in row_disease.items()}

    stats: dict[str, Any] = {"rows": len(res.rows), "rows_rejected": len(res.rejected),
                             "diseases": len(diseases), "formulations": 0, "doses": 0,
                             "anupana": 0, "duplicates_dropped": 0,
                             "care_levels": dict(Counter(r.care_level for r in res.rows)),
                             "route_basis": dict(Counter(route_and_basis(r, rule)[1] or "none"
                                                         for r in res.rows)),
                             "cell_checks": dict(res.checks)}
    for fkey, frows in forms.items():
        staged.append(_formulation(fkey, frows, source_id, registry, by_row, hazards, stats,
                                   rule))
    stats["hazard_formulations"] = {k: sum(1 for s in staged if s.kind == "formulation"
                                           and getattr(s.record, k)) for k in HAZARD_FLAGS}
    stats["red_flag_diseases"] = sum(1 for s in staged if s.kind == "disease"
                                     and s.record.red_flag)
    return staged, stats


def caption_subject(caption: str) -> str | None:
    """What a caption is for: 'Table 6.8: Medicines for Dengue fever' -> 'Dengue fever'."""
    m = caption_match(caption)
    title = m.group(3) if m else caption
    s = re.search(r"\bfor\s+(.+)$", title)
    return clean_spaces(s.group(1)) if s else None


def disease_of(row: StgRow, flags: Any) -> tuple[str, bool]:
    """The disease a row is staged under: its chapter, unless the table sub-heading or the
    caption subject matches a red flag (e.g. 'Medicines for Dengue fever', 'Acute stroke ...'):
    then that text, as its own red-flagged Disease, so its medicines never surface for the
    chapter. A chapter that is itself red-flagged keeps all its rows (nothing to separate).
    Returns (name, is_sub)."""
    if match_red_flags(row.chapter, flags, disease=True):
        return row.chapter, False
    for ctx in (row.group, caption_subject(row.caption)):
        if ctx and match_red_flags(ctx, flags, disease=True):
            return ctx, True
    return row.chapter, False


def _formulation(fkey: str, frows: list[StgRow], source_id: str, registry: IdRegistry,
                 disease_ids: dict[int, str], hazards: list[Hazard],
                 stats: dict[str, Any], rule: RouteRule | None) -> Staged:
    names = list(OrderedDict.fromkeys(r.get("drug") or "" for r in frows))
    refs: OrderedDict[int | None, SourceRef] = OrderedDict()
    doses: list[SourcedText] = []
    anupana: list[SourcedText] = []
    indications: list[str] = []
    seen: set[tuple[Any, ...]] = set()
    hz: dict[str, Hazard] = {}
    flags_out: list[str] = []
    for r in frows:
        did = disease_ids[id(r)]
        refs.setdefault(r.printed_page, SourceRef(
            source_id=source_id, page=r.printed_page,
            raw_text_ref=f"{source_id}/p{r.pdf_page:04d}"))
        if did not in indications:
            indications.append(did)
        for h in find_hazards(f"{r.get('drug')} {r.get('dose') or ''}", hazards):
            hz[h.id] = h
        anu = r.get("anupana")
        if anu and CELL_ROUTE.search(anu):  # a route printed in the anupana column
            flags_out.append(f"anupana cell '{anu}' prints a route, not a vehicle "
                             f"(p{r.printed_page}); used as route, not stored as anupana")
            anu = None
        for kind, text, out in (("dose", dose_text(r), doses), ("anupana", anu, anupana)):
            if text is None:
                continue
            k = (kind, r.printed_page, did, text)
            if k in seen:
                stats["duplicates_dropped"] += 1
                flags_out.append(f"{kind} '{text}' repeated on p{r.printed_page} "
                                 f"({r.caption}); first kept")
                continue
            seen.add(k)
            route, basis = route_and_basis(r, rule) if kind == "dose" else (None, None)
            conflict = kind == "dose" and route_conflict(r, row_route(r))
            per_day = kind == "dose" and per_day_conflict(r)
            suspect = kind == "dose" and (misprint(r.get("dose")) or r.get("dose") is None
                                          or per_day)
            if suspect:
                stats["doses_suspect"] = stats.get("doses_suspect", 0) + 1
                why = ("no dose printed" if r.get("dose") is None
                       else "per-day dose header but a per-dose frequency" if per_day
                       else "looks misprinted")
                flags_out.append(f"dose '{r.get('dose')}': {why} (p{r.printed_page}); "
                                 "kept verbatim, suspect")
            if conflict:
                stats["route_conflicts"] = stats.get("route_conflicts", 0) + 1
                flags_out.append(f"printed route '{row_route(r)}' contradicts the row's timing "
                                 f"(p{r.printed_page}); route_conflict")
            out.append(SourcedText(text=text, source_id=source_id, page=r.printed_page,
                                   disease_id=did, care_level=r.care_level,
                                   route=route, route_basis=basis, suspect=suspect,
                                   route_conflict=conflict))
    form = next((r.get("dosage_form") for r in frows if r.get("dosage_form")), None)
    rec = Formulation(
        id=registry.get_or_create("formulation", fkey),
        name=names[0], name_variants=names[1:], type=dosage_type(form, names[0]),
        indications=indications, dose=doses, anupana=anupana, in_bd_official=False,
        sources=list(refs.values()), hazard_ids=sorted(hz),
        **{k: any(h.kind == k for h in hz.values()) for k in HAZARD_FLAGS},
    )
    raw = [{"pdf_page": r.pdf_page, "printed_page": r.printed_page, "chapter": r.chapter,
            "caption": r.caption, "care_level": r.care_level, "route": row_route(r),
            "route_basis": route_and_basis(r, rule)[1], "level_basis": r.level_basis,
            "dose_header": r.dose_label, "filled_from_merged_cell": r.filled, "manual": r.manual,
            "footnotes": {k: c.footnotes for k, c in r.cells.items() if c.footnotes},
            "group": r.group, "merged_lines": r.merged_lines,
            **{k: c.text for k, c in r.cells.items()}, **r.extra} for r in frows]
    stats["formulations"] += 1
    stats["doses"] += len(doses)
    stats["anupana"] += len(anupana)
    return Staged("formulation", rec, raw_text=raw, aux={
        "printed_forms": sorted({r.get("dosage_form") or "" for r in frows}),
        "footnotes": sorted({f for r in frows for f in r.cells["drug"].footnotes}),
        "extra_columns": [r.extra for r in frows if r.extra],
    }, flags=flags_out)


def write_report(res: ParseResult, out: Path) -> None:
    """Captions, skipped tables and rejected rows, for the human check."""
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"cell_checks": dict(res.checks), "captions": res.captions,
                               "subheadings": res.subheadings,
                               "skipped_tables": res.skipped_tables,
                               "rejected_rows": res.rejected}, ensure_ascii=False, indent=1),
                   encoding="utf-8")


def main() -> None:
    """CLI: parse one STG and write `staging/<source>.jsonl` plus a parse report."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--source", default="AYUSH_STG_2017")
    ap.add_argument("--config", default="kb/config/sources.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    registry = IdRegistry(cfg.registry)
    raw = raw_page_dir(cfg, args.source)
    printed = {p.pdf_page: p.printed_page for p in read_pages(raw)}
    res = parse_pdf(cfg.source(args.source).path, printed,
                    heading_levels=args.source in HEADING_LEVEL_SOURCES)
    staged, stats = build_stg(cfg, args.source, registry, res)
    out = cfg.processed_dir / "staging" / f"{args.source}.jsonl"
    write_staged(out, staged)
    registry.save()
    write_report(res, cfg.private_dir / f"{args.source.lower()}_parse.json")  # source text
    print(f"{out}: {json.dumps(stats)}")


if __name__ == "__main__":
    main()

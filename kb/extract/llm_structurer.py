"""Copy-only LLM structuring of medicine tables: page text or page image -> table rows.

The LLM may only copy and restructure what is printed on the page. Three guards:
1. The system prompt forbids adding, completing, translating or correcting anything.
2. Every non-empty field of every row is checked against the page text (`verify_row`):
   it must appear verbatim (whitespace-insensitive), or at least all its words and every
   number must occur on the page. Rows failing the check are rejected, never stored.
3. The raw page text (and the model's raw JSON) are kept next to the extracted rows.

For scanned pages (BD_TG) the reference text for check 2 is the Tesseract OCR of the page;
numbers must match exactly, words fuzzily, because OCR misreads letters (see `verify_row`).

Responses are cached on disk by a hash of (model, prompt, inputs), so reruns cost nothing.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from backend.app.llm import LLMClient
from kb.textnorm import strip_diacritics

PROMPT_VERSION = "medtable-v1"

SYSTEM_PROMPT = """You transcribe medicine tables from one page of an Ayurvedic treatment \
guideline into JSON. You are a copy machine, not an expert.

Rules (all mandatory):
- Copy text exactly as printed on this page: same spelling, same numbers, same units, same \
abbreviations (bd, tds, gm, ml, tsf). Do not correct spelling, expand abbreviations, \
translate, convert units or normalise names.
- Never add anything that is not printed on this page: no drugs, doses, durations, anupana, \
routes, contraindications, plant names or disease names from your own knowledge. If a cell \
is empty or not shown, use null.
- One row per drug entry in a medicine table. Copy the drug name as printed, without \
footnote or reference numbers attached to it (e.g. "Prabhakara Vati54" -> "Prabhakara Vati").
- `disease` is the disease/condition heading the row belongs to, copied as printed on this \
page; null if the page does not show it.
- `group` is a sub-heading such as "Single drugs" or "Compound drugs" if printed; else null.
- A value that spans several cells or lines belongs to one row; do not split one drug \
into several rows and do not merge different drugs.
- If a cell applies to several rows (a merged cell, e.g. Route "Oral" or a contraindication \
spanning rows), copy it into every row it visibly spans.
- Ignore text that is not a medicine table (introductions, diagnosis, diet advice).
- If the page has no medicine table, return an empty `rows` list.
"""


class MedicineRow(BaseModel):
    """One drug row of a medicine table, every field copied verbatim from the page."""

    model_config = ConfigDict(extra="forbid")

    disease: str | None = Field(description="Disease heading for this row, as printed")
    group: str | None = Field(description="Sub-heading such as 'Single drugs', as printed")
    drug: str = Field(description="Drug or formulation name, as printed")
    part_used: str | None = Field(description="Plant part, as printed (e.g. 'fruits')")
    dosage_form: str | None = Field(description="Dosage form, as printed")
    dose: str | None = Field(description="Dose (with duration if in the same cell)")
    time: str | None = Field(description="Time of administration, as printed")
    duration: str | None = Field(description="Duration if in its own column")
    anupana: str | None = Field(description="Anupana / vehicle, as printed")
    route: str | None = Field(description="Route of administration, as printed")
    contraindication: str | None = Field(description="Contraindications / side effects")


class PageRows(BaseModel):
    """All medicine-table rows on one page."""

    model_config = ConfigDict(extra="forbid")

    rows: list[MedicineRow]


ROW_FIELDS = [f for f in MedicineRow.model_fields if f != "drug"] + ["drug"]
_FOOTNOTE = re.compile(r"(?<=[A-Za-z)\]])\d{1,3}\b")
_NUM = re.compile(r"\d+(?:\.\d+)?")
_WORD = re.compile(r"[a-z]+")


def norm_text(s: str) -> str:
    """Lowercase, diacritic-free, unified dashes/quotes, no whitespace."""
    s = strip_diacritics(s).lower()
    s = s.replace("–", "-").replace("—", "-").replace("‐", "-").replace("’", "'")
    s = s.replace("½", "1/2").replace("¼", "1/4")
    return re.sub(r"\s+", "", s)


def numbers(s: str) -> list[str]:
    """Numbers in `s` (decimals kept), read with whitespace intact so that list markers
    such as '2. 15-20' give 2, 15, 20 and not 2.15."""
    s = strip_diacritics(s).replace("½", " 1/2 ").replace("¼", " 1/4 ")
    return _NUM.findall(re.sub(r"(\d)\.(?!\d)", r"\1 ", s))


def _words(s: str) -> list[str]:
    return _WORD.findall(strip_diacritics(s).lower())


@dataclass
class FieldCheck:
    """How one field value was found on the page."""

    field: str
    value: str
    status: str  # exact | tokens | fuzzy | rejected
    detail: str = ""


def check_value(value: str, page_text: str, fuzzy: bool = False) -> tuple[str, str]:
    """Is `value` on the page? Returns (status, detail).

    exact: whitespace-insensitive substring. tokens: every word and number of the value
    occurs on the page (cells split across lines). fuzzy (OCR reference only): every
    number occurs and every word has a close match (ratio >= 0.8). Otherwise rejected.
    """
    page_norm = norm_text(page_text)
    page_nofoot = norm_text(_FOOTNOTE.sub("", page_text))
    v = norm_text(value)
    if v and (v in page_norm or v in page_nofoot):
        return "exact", ""
    page_nums = set(numbers(page_text))
    missing_nums = [n for n in numbers(value) if n not in page_nums]
    if missing_nums:
        return "rejected", f"numbers not on page: {missing_nums}"
    page_words = set(_words(page_text))
    missing = [w for w in _words(value) if w not in page_words]
    if not missing:
        return "tokens", ""
    if fuzzy:
        far = [w for w in missing
               if not any(SequenceMatcher(None, w, p).ratio() >= 0.8 for p in page_words)]
        if not far:
            return "fuzzy", f"OCR-close words: {missing}"
        return "rejected", f"words not on page: {far}"
    return "rejected", f"words not on page: {missing}"


def verify_row(row: MedicineRow, page_text: str, fuzzy: bool = False) -> list[FieldCheck]:
    """Check every non-empty field of a row against the page text."""
    out = []
    for f in ROW_FIELDS:
        value = getattr(row, f)
        if value is None or not str(value).strip():
            continue
        status, detail = check_value(str(value), page_text, fuzzy=fuzzy)
        out.append(FieldCheck(f, str(value), status, detail))
    return out


@dataclass
class PageResult:
    """Rows accepted and rejected on one page, with token usage and cache state."""

    accepted: list[tuple[MedicineRow, list[FieldCheck]]] = field(default_factory=list)
    rejected: list[tuple[MedicineRow, list[FieldCheck]]] = field(default_factory=list)
    raw_json: str = ""
    model: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    cached: bool = False


def _cache_key(model: str, text: str | None, image: bytes | None) -> str:
    h = hashlib.sha256()
    for part in (PROMPT_VERSION, SYSTEM_PROMPT, model, text or ""):
        h.update(part.encode("utf-8"))
        h.update(b"\0")
    h.update(image or b"")
    return h.hexdigest()[:24]


def structure_page(client: LLMClient, *, text: str | None, image: bytes | None,
                   reference_text: str, cache_dir: Path, fuzzy: bool = False) -> PageResult:
    """Structure one page (text and/or image) and verify every field against reference_text."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache = cache_dir / f"{_cache_key(client.model, text, image)}.json"
    result = PageResult(model=client.model)
    if cache.exists():
        stored = json.loads(cache.read_text(encoding="utf-8"))
        parsed = PageRows.model_validate_json(stored["raw_json"])
        result.raw_json, result.cached = stored["raw_json"], True
        result.input_tokens, result.output_tokens = stored["input_tokens"], stored["output_tokens"]
    else:
        prompt = ("Page text layer:\n" + text) if text else "Transcribe the tables in this image."
        res = client.structured(system=SYSTEM_PROMPT, schema=PageRows, text=prompt,
                                images=[image] if image else None)
        parsed = res.parsed
        result.raw_json = res.raw_json
        result.input_tokens, result.output_tokens = res.input_tokens, res.output_tokens
        cache.write_text(json.dumps({"model": res.model, "prompt_version": PROMPT_VERSION,
                                     "raw_json": res.raw_json,
                                     "input_tokens": res.input_tokens,
                                     "output_tokens": res.output_tokens}, ensure_ascii=False),
                         encoding="utf-8")
    for row in parsed.rows:
        checks = verify_row(row, reference_text, fuzzy=fuzzy)
        bad = any(c.status == "rejected" for c in checks)
        (result.rejected if bad else result.accepted).append((row, checks))
    return result


def estimate_tokens(texts: list[str], n_images: int, tokens_per_image: int = 1600,
                    output_per_page: int = 1500) -> dict[str, int]:
    """Rough token estimate (chars/4 for text, a flat cost per image) before a paid run."""
    prompt = len(SYSTEM_PROMPT) // 4
    pages = len(texts) + n_images
    return {"pages": pages,
            "input_tokens": sum(len(t) // 4 for t in texts) + n_images * tokens_per_image
            + pages * prompt,
            "output_tokens": pages * output_per_page}

"""Tests for kb/extract/sources/bd_tg.py (transcript validation and OCR cross-check)."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from kb.extract.llm_structurer import MedicineRow
from kb.extract.sources.bd_tg import UNCLEAR, PageTranscript, TGRow, crosscheck, parse_pages

OCR = """1. Hyper acidity  Single drugs  1.Amoloki (Emblica officinalis)-fruits
3-6 gm bd/tds for 1-2 months  Churna
2.Amaloki Rasayan/dasanga kwath  2. 15-20 ml tds for 4-6 weeks.  Sy/liq"""


def row(**kw: str | None) -> TGRow:
    base = {f: None for f in MedicineRow.model_fields}
    base.update(kw)
    return TGRow(**base)


def page(rows: list[TGRow]) -> PageTranscript:
    return PageTranscript(pdf_page=21, printed_page=22, transcriber="t",
                          has_medicine_table=True, rows=rows)


def test_parse_pages() -> None:
    assert parse_pages("1-3,7") == [1, 2, 3, 7]


def test_transcript_forbids_extra_fields() -> None:
    with pytest.raises(ValidationError):
        PageTranscript(pdf_page=1, printed_page=2, transcriber="t", has_medicine_table=False,
                       confidence=0.9)


def test_crosscheck_agree_disagree_and_unclear() -> None:
    ok = row(drug="Amoloki (Emblica officinalis)", dose="3-6 gm bd/tds for 1-2 months")
    assert crosscheck(page([ok]), OCR) == ("agree", [])
    bad = row(drug="Amaloki Rasayan", dose="15-25 ml tds for 4-6 weeks")
    status, dis = crosscheck(page([ok, bad]), OCR)
    assert status == "disagree" and [(d.row, d.field) for d in dis] == [(2, "dose")]
    assert crosscheck(page([row(drug="X", dose=UNCLEAR)]), OCR) == ("agree", [])
    assert crosscheck(page([ok]), None) == ("ocr_missing", [])
    assert crosscheck(page([]), OCR) == ("no_rows", [])


def test_numbers_keep_list_markers_apart() -> None:
    from kb.extract.llm_structurer import numbers
    assert numbers("2. 15-20 ml tds for 4-6") == ["2", "15", "20", "4", "6"]
    assert numbers("1.5-2.5 ml") == ["1.5", "2.5"]
    assert numbers("½ - 1 stick/day") == ["1", "2", "1"]


def test_crosscheck_ignores_ocr_letter_noise() -> None:
    ocr = "1. Amloky 3-4 pes /day for 2-3 wks"
    assert crosscheck(page([row(drug="Amloky", dose="3-4 pcs /day for 2-3 wks")]), ocr) == (
        "agree", [])


def test_tg_row_flags_default_and_validate() -> None:
    r = row(drug="X", dose="500 ml bd")
    assert r.dose_alignment == "as_printed" and r.dose_suspect is False
    with pytest.raises(ValidationError):
        TGRow(**{**r.model_dump(), "dose_alignment": "guessed"})


def test_note_scope_values() -> None:
    assert row(drug="X").note_scope == "row"
    assert TGRow(**{**row(drug="X").model_dump(), "note_scope": "block"}).note_scope == "block"
    with pytest.raises(ValidationError):
        TGRow(**{**row(drug="X").model_dump(), "note_scope": "page"})


def test_route_conflict_default_and_set() -> None:
    assert row(drug="X").route_conflict is False
    r = TGRow(**{**row(drug="Gandhok malam").model_dump(), "route_conflict": True})
    assert r.route is None and r.route_conflict


def test_purification_pages_never_reach_the_kb(tmp_path) -> None:
    """Purification (display=False) pages hold no rows and are skipped by iter_kb_rows."""
    from kb.config import load_config
    from kb.extract.sources.bd_tg import iter_kb_rows
    from tests.kb_fixtures import make_kb_tree

    cfg = load_config(make_kb_tree(tmp_path, {}), root=tmp_path)
    folder = tmp_path / "processed" / "raw" / "BD_TG" / "transcribed"
    folder.mkdir(parents=True)
    secret = "Vamana: give 1 litre salt water then induce vomiting"
    purif = PageTranscript(pdf_page=68, printed_page=69, transcriber="t", has_medicine_table=False,
                           display=False, reference_text=secret)
    table = page([row(drug="Amoloki", dose="3-6 gm bd")])
    (folder / "p0068.json").write_text(purif.model_dump_json(), encoding="utf-8")
    (folder / "p0021.json").write_text(table.model_dump_json(), encoding="utf-8")
    out = list(iter_kb_rows(cfg))
    assert [r.drug for _, r in out] == ["Amoloki"]
    assert all(t.display for t, _ in out)
    assert secret not in " ".join(r.model_dump_json() + t.page_note for t, r in out)


def test_display_false_page_cannot_hold_rows() -> None:
    with pytest.raises(ValidationError, match="must not hold rows"):
        PageTranscript(pdf_page=68, printed_page=69, transcriber="t", has_medicine_table=False,
                       display=False, rows=[row(drug="X")])
    with pytest.raises(ValidationError, match="reference_text"):
        PageTranscript(pdf_page=21, printed_page=22, transcriber="t", has_medicine_table=False,
                       reference_text="x")


def test_alignment_fields_default_and_ambiguous() -> None:
    r = row(drug="X")
    assert (r.form_alignment, r.route_alignment) == ("as_printed", "as_printed")
    a = TGRow(**{**r.model_dump(), "dosage_form": "churna/cap abaleha",
                 "form_alignment": "ambiguous"})
    assert a.dosage_form == "churna/cap abaleha" and a.form_alignment == "ambiguous"
    with pytest.raises(ValidationError):
        TGRow(**{**r.model_dump(), "form_alignment": "inferred"})


def test_inferred_review_lists_every_inferred_row(tmp_path) -> None:
    from kb.config import load_config
    from kb.extract.sources.bd_tg import write_inferred_review
    from tests.kb_fixtures import make_kb_tree

    cfg = load_config(make_kb_tree(tmp_path, {}), root=tmp_path)
    folder = tmp_path / "processed" / "raw" / "BD_TG" / "transcribed"
    folder.mkdir(parents=True)
    t = page([row(disease="Cirrhosis", group="Single drugs", drug="Arogya bardhini",
                  dose="250-500mg bd", dose_alignment="inferred", dose_suspect=True),
              row(disease="Cirrhosis", group="Single drugs", drug="Kalomegh",
                  dose="1-2 tab bd", dose_alignment="inferred"),
              row(disease="Cirrhosis", group="Single drugs", drug="Bhumi amla", dose="3 gm")])
    (folder / "p0021.json").write_text(t.model_dump_json(), encoding="utf-8")
    out = tmp_path / "inferred.html"
    assert write_inferred_review(cfg, [21, 22], out) == 2
    text = out.read_text(encoding="utf-8")
    assert "Arogya bardhini" in text and "Bhumi amla" in text  # context row shown
    assert text.count("&#9744;") == 2 and "class='s'" in text and "class='i'" in text

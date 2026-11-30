"""Tests for the STG parser rules added after the kb-verifier runs (all three AYUSH STGs)."""

from __future__ import annotations

from pathlib import Path

import pymupdf

from kb.config import load_config
from kb.extract.route_rule import load_route_rule
from kb.extract.sources.ayush_stg import (
    LEVEL_HEADING,
    Cell,
    Char,
    Columns,
    ParseResult,
    StgRow,
    build_stg,
    caption_match,
    chapter_title,
    header_columns,
    heading_above,
    page_chars,
    route_and_basis,
    route_conflict,
    toc_chapters,
)
from kb.registry import IdRegistry
from tests.kb_fixtures import make_kb_tree


def row(caption: str = "Table 1.3: Medicines at level 1 for Vataja Kasa", **cells: str) -> StgRow:
    return StgRow(1, 2, "KASA (COUGH)", caption, "1.3", 1,
                  {k: Cell(v, [], v) for k, v in cells.items()})


def test_caption_variants() -> None:
    for text, no, title in [("Table 1.3: Medicines at level 1 for Kasa", ("1", "3"), "Medicines"),
                            ("Table 7:", ("7", None), ""),
                            ("Table No: 10 List of Rasayana drugs", ("10", None), "List"),
                            ("Table No.7: Some formulations", ("7", None), "Some"),
                            ("Table no. 11: Examination of Ama:", ("11", None), "Examination")]:
        m = caption_match(text)
        assert m is not None, text
        assert (m.group(1), m.group(2)) == no and m.group(3).startswith(title)
    assert caption_match("Table shows the results") is None


def test_header_with_serial_blank_and_variant_names() -> None:
    names = ["S. No.", "Drug Name", "Dose form", "Dose (per day)", "Time", "Duration", "",
             "Adjuvant / Anupana"]
    boxes = [(i * 50.0, 0.0, i * 50.0 + 50, 10.0) for i in range(len(names))]
    h = header_columns([Cell(t, [], "") for t in names], boxes)
    assert h is not None
    assert [r[2] for r in h.ranges] == ["serial", "drug", "dosage_form", "dose", "time",
                                        "duration", "duration", "anupana"]
    assert header_columns([Cell(t, [], "") for t in ["S.No.", "Symptoms", "Meaning", "x",
                                                     "y", "z", "", "w"]], boxes) is None


def test_merged_cell_goes_to_first_column_it_covers() -> None:
    cols = Columns([(0, 100, "drug"), (100, 150, "dosage_form"), (150, 200, "dose"),
                    (200, 300, "time"), (300, 380, "anupana")])
    assert cols.field_for((150, 0, 380, 10)) == "dose"         # spans Dose..Anupana
    assert cols.field_for((205, 0, 300, 10)) == "time"         # ordinary cell
    assert cols.field_at((290 + 372) / 2) == "anupana"


def test_heading_above_takes_only_the_block_next_to_the_table() -> None:
    lines = [(269, 284, "All patients may be given external applications"),
             (284, 299, "Kottamchukkadi Taila, Bala Taila"),
             (322, 337, "Patients with prophylactic treatment after a history of TIA"),
             (337, 352, "(Treatment strategies of Hypertension)")]
    assert heading_above(lines) == [lines[2][2], lines[3][2]]
    assert heading_above([]) == []


def test_level_heading_pattern() -> None:
    for t in ("At Level 2: (CHC/Small hospitals", "AT LEVEL 1- Solo Physician Clinic",
              "Level 3- (Ayush hospitals", "LEVEL 2: (CHC"):
        assert LEVEL_HEADING.match(t), t
    for t in ("Level-1 may be continued if appropriate", "levels of risk",
              "Same as mentioned earlier at Level 1"):
        assert not LEVEL_HEADING.match(t), t


def test_anupana_must_be_a_vehicle() -> None:
    rule = load_route_rule()
    for empty in (None, "", "-", "Nil", "NA", "none", "After food", "In empty stomach",
                  "Before food on appetite"):
        assert not rule.anupana_printed(empty), empty
    for ok in ("Honey", "Warm water", "Before food on appetite, warm water", "Lukewarm water"):
        assert rule.anupana_printed(ok), ok
    nil = row(drug="Dashamool- arishta", dosage_form="Arishta", dose="20 ml", anupana="Nil")
    assert route_and_basis(nil, rule) == (None, None)


def test_route_words_in_drug_dose_or_time_cells_are_printed_routes() -> None:
    rule = load_route_rule()
    nasya = row(drug="Shadabindu Taila Nasya", dosage_form="Oil",
                dose="3 drops in each nostril", anupana="-")
    assert route_and_basis(nasya, rule) == ("3 drops in each nostril", "source")
    scalp = row(drug="Dashamoola Taila for Abhyanga on scalp", dosage_form="Oil", dose="15 ml")
    assert route_and_basis(scalp, rule)[1] == "source"
    mouth = row(drug="Kshirivriksha Kashaya", dosage_form="Kwatha", dose="40 ml",
                time="10 min retention in mouth / twice a day", anupana="Water")
    assert route_and_basis(mouth, rule) == ("10 min retention in mouth / twice a day", "source")


def test_external_caption_route_with_meal_timing_is_a_conflict() -> None:
    rule = load_route_rule()
    cap = "Table 26.2: Medicines used for Yoni Prakshalana in Shweta Pradara"
    oral_row = row(caption=cap, drug="Pushyanuga Churna", dosage_form="Churna", dose="3-5 gm",
                   time="After meal/ thrice daily")
    assert route_conflict(oral_row, "Yoni Prakshalana")
    assert route_and_basis(oral_row, rule) == (None, None)
    wash = row(caption=cap, drug="Nimba Patra Kwatha", dosage_form="Decoction", dose="500 ml",
               time="Twice daily morning & evening")
    assert not route_conflict(wash, "Yoni Prakshalana")
    assert route_and_basis(wash, rule) == ("Yoni Prakshalana", "source")


def test_chapter_title_from_large_print() -> None:
    title = [Char(c, 100 + i * 10, 70, 110 + i * 10, 89, 19.0) for i, c in enumerate("GOUT")]
    body = [Char(c, 100 + i * 5, 300, 105 + i * 5, 312, 12.0) for i, c in enumerate("text")]
    assert chapter_title(title + body, 828) == "GOUT"
    assert chapter_title(body, 828) is None


def _pdf(path: Path, pages: list[list[tuple[float, float, str, float]]]) -> None:
    doc = pymupdf.open()
    for items in pages:
        p = doc.new_page()
        for x, y, text, size in items:
            p.insert_text((x, y), text, fontsize=size)
    doc.save(path)


def test_toc_chapters(tmp_path: Path) -> None:
    pdf = tmp_path / "toc.pdf"
    _pdf(pdf, [[(72, 72, "TABLE OF CONTENTS", 14), (72, 100, "1. Diabetes Mellitus 1", 11),
                (72, 120, "2. Gout 3", 11)]] + [[(72, 72, "body", 11)]] * 4)
    with pymupdf.open(pdf) as doc:
        chapters = toc_chapters(doc, {1: 1, 2: 1, 3: 2, 4: 3, 5: 4})
    assert chapters == {2: "Diabetes Mellitus", 3: "Diabetes Mellitus", 4: "Gout", 5: "Gout"}


def test_overprinted_fake_bold_is_read_once(tmp_path: Path) -> None:
    pdf = tmp_path / "bold.pdf"
    _pdf(pdf, [[(72, 72, "Drugs", 11), (72.3, 72, "Drugs", 11)]])
    with pymupdf.open(pdf) as doc:
        text = "".join(c.c for c in page_chars(doc[0]))
    assert text == "Drugs"


def test_empty_dose_cell_is_suspect(tmp_path: Path) -> None:
    cfg = load_config(make_kb_tree(tmp_path, {}), root=tmp_path)
    folder = tmp_path / "processed" / "raw" / "AYUSH_STG_2017"
    folder.mkdir(parents=True)
    (folder / "pages.csv").write_text("pdf_page,printed_page,chars,needs_ocr,ocr_status\n"
                                      "1,2,100,0,\n", encoding="utf-8")
    res = ParseResult(rows=[row(drug="Pippali roasted with Tila Taila", dosage_form="Powder",
                                time="Twice a day", anupana="Sharkara")])
    staged, _ = build_stg(cfg, "AYUSH_STG_2017", IdRegistry(cfg.registry), res)
    f = next(s.record for s in staged if s.kind == "formulation")
    assert f.dose[0].text == "Twice a day" and f.dose[0].suspect


def test_abbreviated_and_heading_routes() -> None:
    rule = load_route_rule()
    for cell in ("Ext application", "Lepana – E/A", "Mix with ghee and apply on affected area",
                 "1-2 times for oral administration"):
        r = row(drug="X", dosage_form="Churna", dose="3 gm", time=cell, anupana="Water")
        assert route_and_basis(r, rule) == (cell, "source"), cell
    from kb.extract.sources.ayush_stg import ROUTE_SUBHEADING
    for h in ("EXTERNAL MEDICATIONS:", "INTERNAL MEDICATIONS:", "External Application-",
              "External Applications", "b. Bahir Parimarjana Chikitsa",
              "Drugs for internal usage:"):
        assert ROUTE_SUBHEADING.match(h), h
    assert not ROUTE_SUBHEADING.match("Gutika formulations")


def test_dose_header_qualifier_is_kept() -> None:
    from kb.extract.sources.ayush_stg import dose_text

    r = row(drug="Shilajatu", dose="250-500mg", time="Before meal", duration="30 days")
    r.dose_label = "Dose (per day)"
    assert dose_text(r) == "Dose (per day): 250-500mg; Before meal; 30 days"
    r.dose_label = "Dose"
    assert dose_text(r) == "250-500mg; Before meal; 30 days"


def test_per_day_header_with_per_dose_frequency_is_suspect() -> None:
    from kb.extract.sources.ayush_stg import per_day_conflict

    r = row(drug="Chandraprabha vati", dose="250 mg thrice a day", time="Before meal")
    r.dose_label = "Dose (per day)"
    assert per_day_conflict(r)
    r2 = row(drug="Nishamalaki churna", dose="3-6 gm three divided doses", time="Before meal")
    r2.dose_label = "Dose (per day)"
    assert not per_day_conflict(r2)
    r3 = row(drug="Triphala", dose="3-5gm", time="OD/BD")
    r3.dose_label = "Dose/ day"
    assert per_day_conflict(r3)
    r4 = row(drug="Triphala", dose="3-5gm", time="BD")
    r4.dose_label = "Dose"
    assert not per_day_conflict(r4)


def test_khanda_paka_and_sattwa_are_rule_forms() -> None:
    rule = load_route_rule()
    for form in ("Khanda", "Guda Paka", "Sattwa"):
        r = row(drug="Haridrakhanda", dosage_form=form, dose="5 g", anupana="Milk")
        assert route_and_basis(r, rule) == ("oral", "rule"), form
    no_anupana = row(drug="Haridrakhanda", dosage_form="Khanda", dose="5 g")
    assert route_and_basis(no_anupana, rule) == (None, None)

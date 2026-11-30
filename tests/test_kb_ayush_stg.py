"""Tests for kb/extract/sources/ayush_stg.py (rule-based STG table parser)."""

from __future__ import annotations

from pathlib import Path

import pymupdf
import pytest

from kb.config import load_config
from kb.extract.sources.ayush_stg import (
    Cell,
    Char,
    Columns,
    StgRow,
    build_stg,
    caption_route,
    caption_subject,
    disease_names,
    disease_of,
    dose_text,
    header_columns,
    join_chars,
    parse_pdf,
    row_route,
    same_characters,
)
from kb.registry import IdRegistry
from kb.safety.dose_display import EXTERNAL_ROUTE_MESSAGE, HOSPITAL_LEVEL_MESSAGE, view_dose
from kb.safety.red_flags import load_red_flags
from tests.kb_fixtures import dose_ctx, make_kb_tree


def chars(text: str, x: float = 0, y: float = 0, size: float = 11, w: float = 5) -> list[Char]:
    return [Char(c, x + i * w, y, x + (i + 1) * w, y + size, size) for i, c in enumerate(text)]


def row(**cells: str) -> StgRow:
    group = cells.pop("group", None)
    caption = cells.pop("caption", "Table 1.3: Medicines at level 1 for Vataja Kasa")
    return StgRow(1, 2, "KASA (COUGH)", caption, "1.3", 1,
                  {k: Cell(v, [], v) for k, v in cells.items()}, group=group)


def test_join_chars_drops_footnote_digits_keeps_small_letters() -> None:
    body = chars("Vasa Svarasa")
    note = [Char("8", 61, -2, 64, 4, 6.4)]
    text, notes = join_chars(body + note + chars(" +", x=65))
    assert text == "Vasa Svarasa +" and notes == ["8"]
    day = chars("From 15") + [Char("t", 36, -2, 39, 4, 6.4), Char("h", 39, -2, 42, 4, 6.4)]
    text, notes = join_chars(day + chars(" day", x=42))
    assert text == "From 15th day" and notes == []


def test_join_chars_orders_wrapped_lines() -> None:
    text, _ = join_chars(chars("Luke warm", y=20) + chars("water", y=34))
    assert text == "Luke warm water"


def test_same_characters_check() -> None:
    assert same_characters(Cell("20 - 40 ml", [], "20 40 ml\n-"))
    assert same_characters(Cell("Vasa Svarasa", ["8"], "VasaSvarasa8"))
    assert not same_characters(Cell("20 - 40 ml", [], "20 - 4 ml"))


def test_header_columns_variants_and_route_header() -> None:
    boxes = [(0, 0, 50, 10), (50, 0, 100, 10), (100, 0, 150, 10), (150, 0, 200, 10)]
    h = header_columns([Cell(t, [], "") for t in ("Drug", "Dosage form", "Dosage", "Durations")],
                       boxes)
    assert h is not None and [r[2] for r in h.ranges] == ["drug", "dosage_form", "dose",
                                                           "duration"]
    o = header_columns([Cell(t, [], "") for t in ("Orally", "Dose", "Dosage form", "Anupana")],
                       boxes)
    assert o is not None and o.route == "Orally" and o.ranges[0][2] == "drug"
    assert header_columns([Cell(t, [], "") for t in ("Types", "Features", "x", "y")],
                          boxes) is None


def test_columns_line_up_with_page_shift_but_not_other_text_column() -> None:
    cols = Columns([(72, 172, "drug"), (172, 235, "dosage_form"), (235, 321, "dose"),
                    (321, 570, "time")])
    shifted = [(84, 0, 178, 1), (178, 0, 241, 1), (241, 0, 327, 1), (327, 0, 555, 1)]
    assert cols.lines_up((84, 0, 555, 1), shifted)
    assert cols.field_at(290) == "dose"  # x 290 on the shifted page is the dose column
    narrow = [(339, 0, 420, 1), (420, 0, 576, 1)]
    assert not cols.lines_up((339, 0, 576, 1), narrow)


def test_caption_helpers() -> None:
    assert caption_route("Table 26.2: Medicines used for Yoni Prakshalana in Shweta "
                         "Pradara") == "Yoni Prakshalana"
    assert caption_route("Table 1.3: Medicines at level 1 for Vataja Kasa") is None
    assert caption_subject("Table 6.8: Medicines for Dengue fever") == "Dengue fever"
    assert disease_names("KASA (COUGH)") == ("Kasa", "Cough")
    assert disease_names("PAKSHAGHATA") == (None, "Pakshaghata")


def test_route_only_when_printed() -> None:
    assert row_route(row(drug="Vasa", dose="3 gm", time="Twice a day")) is None
    oil = row(drug="Nirgundi Taila", dosage_form="Taila", time="For External Application")
    assert row_route(oil) == "For External Application"
    assert dose_text(oil) == "For External Application"
    assert dose_text(row(drug="X", dose="3 gm", time="Twice a day", duration="2 weeks")) == \
        "3 gm; Twice a day; 2 weeks"


def test_red_flag_caption_or_subheading_gets_its_own_disease() -> None:
    flags = load_red_flags()
    dengue = row(drug="X", dose="1", caption="Table 6.8: Medicines for Dengue fever")
    assert disease_of(dengue, flags) == ("Dengue fever", True)
    stroke = row(drug="X", dose="1", group="Acute stroke - Remotest Level 1")
    assert disease_of(stroke, flags)[1] is True
    assert disease_of(row(drug="X", dose="1"), flags) == ("KASA (COUGH)", False)


# --- end to end on a generated PDF -------------------------------------------------------

def _grid(page: pymupdf.Page, x: list[float], y: list[float]) -> None:
    for xi in x:
        page.draw_line((xi, y[0]), (xi, y[-1]))
    for yi in y:
        page.draw_line((x[0], yi), (x[-1], yi))


def _cell(page: pymupdf.Page, x: float, y: float, text: str, note: str = "") -> None:
    page.insert_text((x + 3, y + 13), text, fontsize=11)
    if note:
        width = pymupdf.get_text_length(text, fontsize=11)
        page.insert_text((x + 3 + width + 1, y + 8), note, fontsize=6.4)


def make_stg_pdf(path: Path) -> None:
    doc = pymupdf.open()
    xs = [72, 200, 280, 360, 460, 560]
    head = ["Drugs", "Dosage form", "Dose", "Time", "Anupana"]
    # page 1: header table, level 2
    p = doc.new_page()
    p.insert_text((250, 30), "KASA (COUGH)", fontsize=10)
    p.insert_text((150, 90), "Table 1.7: Medicines at level 2 for Vataja Kasa", fontsize=11)
    ys = [100, 120, 140, 160]
    _grid(p, xs, ys)
    for i, t in enumerate(head):
        _cell(p, xs[i], ys[0], t)
    for i, t in enumerate(["Talishadi Choorna", "Powder", "3 gm", "Twice a day", "Honey"]):
        _cell(p, xs[i], ys[1], t, "17" if i == 0 else "")
    for i, t in enumerate(["Nirgundi Taila", "Taila", "", "For External", ""]):
        _cell(p, xs[i], ys[2], t)
    # page 2: headerless continuation (same columns) + a table for another caption
    p = doc.new_page()
    p.insert_text((250, 30), "KASA (COUGH)", fontsize=10)
    ys = [60, 80, 100]
    _grid(p, xs, ys)
    for i, t in enumerate(["Vasa Svarasa", "Swarasa", "20 ml", "Twice a day", "Honey"]):
        _cell(p, xs[i], ys[0], t, "8" if i == 0 else "")
    for i, t in enumerate(["Sitopaladi Churna", "Churna", "2-3 gm", "Twice a day", "Madhu"]):
        _cell(p, xs[i], ys[1], t)
    p.insert_text((150, 150), "Table 1.8: Types of Kasa with their characteristics",
                  fontsize=11)
    ys = [160, 180, 200]
    _grid(p, xs[:3], ys)
    _cell(p, xs[0], ys[0], "Type")
    _cell(p, xs[1], ys[0], "Features")
    _cell(p, xs[0], ys[1], "Vataja")
    _cell(p, xs[1], ys[1], "Dry cough")
    doc.save(path)


@pytest.fixture()
def stg(tmp_path: Path):
    pdf = tmp_path / "stg.pdf"
    make_stg_pdf(pdf)
    return parse_pdf(pdf, {1: 7, 2: 8})


def test_parse_generated_pdf(stg) -> None:
    rows = {r.get("drug"): r for r in stg.rows}
    assert set(rows) == {"Talishadi Choorna", "Nirgundi Taila", "Vasa Svarasa",
                         "Sitopaladi Churna"}
    t = rows["Talishadi Choorna"]
    assert (t.get("dose"), t.get("anupana"), t.care_level, t.printed_page) == \
        ("3 gm", "Honey", 2, 7)
    assert t.cells["drug"].footnotes == ["17"]
    v = rows["Vasa Svarasa"]  # headerless table on the next page continues Table 1.7
    assert v.caption.startswith("Table 1.7") and v.cells["drug"].footnotes == ["8"]
    assert row_route(rows["Nirgundi Taila"]) == "For External"
    assert stg.checks["find_tables_differs"] == 0 and stg.checks["page_text_rejected"] == 0
    assert any(s["why"] == "not a medicine caption" for s in stg.skipped_tables)


def test_build_records_and_display(tmp_path: Path, stg) -> None:
    cfg = load_config(make_kb_tree(tmp_path, {}), root=tmp_path)
    folder = tmp_path / "processed" / "raw" / "AYUSH_STG_2017"
    folder.mkdir(parents=True)
    (folder / "pages.csv").write_text(
        "pdf_page,printed_page,chars,needs_ocr,ocr_status\n1,7,100,0,\n2,8,100,0,\n",
        encoding="utf-8")
    staged, stats = build_stg(cfg, "AYUSH_STG_2017", IdRegistry(cfg.registry), stg)
    forms = {s.record.name: s.record for s in staged if s.kind == "formulation"}
    dis = [s.record for s in staged if s.kind == "disease"]
    assert [(d.name_ayurvedic, d.name_english) for d in dis] == [("Kasa", "Cough")]
    t = forms["Talishadi Choorna"]
    assert not t.in_bd_official and t.dose[0].text == "3 gm; Twice a day"
    assert t.dose[0].care_level == 2 and t.dose[0].page == 7
    assert [a.text for a in t.anupana] == ["Honey"]
    v = view_dose(t.dose[0], dose_ctx())
    assert v.dose is None and any(HOSPITAL_LEVEL_MESSAGE in m for m in v.messages)
    oil = forms["Nirgundi Taila"].dose[0]
    assert oil.route == "For External"
    assert EXTERNAL_ROUTE_MESSAGE in view_dose(oil, dose_ctx()).messages
    assert stats["rows"] == 4 and stats["care_levels"] == {2: 4}


# --- researcher route rule (kb/config/route_rules.yaml) ----------------------------------

def test_route_rule_all_conditions() -> None:
    from kb.extract.route_rule import load_route_rule
    from kb.extract.sources.ayush_stg import route_and_basis

    rule = load_route_rule()
    assert rule.decided_by == "researcher"
    ok = row(drug="Talishadi Churna", dosage_form="Churna", dose="3 gm", anupana="Honey")
    assert route_and_basis(ok, rule) == ("oral", "rule")
    assert route_and_basis(row(drug="Sitopaladi", dosage_form="Powder", dose="3 gm",
                               anupana="Madhu"), rule) == ("oral", "rule")
    not_oral = [
        row(drug="Talishadi Churna", dosage_form="Churna", dose="3 gm"),               # no anupana
        row(drug="Talishadi Churna", dosage_form="Churna", dose="3 gm", anupana="-"),  # '-' only
        row(drug="Nirgundi", dosage_form="Oil", dose="10 ml", anupana="Milk"),         # oil form
        row(drug="Haridra", dosage_form="Granules", dose="6 gm", anupana="Water"),     # not listed
        row(drug="Bala Taila", dosage_form="Ghrita", dose="5 ml", anupana="Milk"),     # taila name
        row(drug="Kshara", dosage_form="Churna as pichu, shirolepa", dose="1 gm",
            anupana="Honey"),                                                         # pichu
        row(drug="Triphala", dosage_form="Kwatha", dose="40 ml", anupana="Water",
            group="Kriya kalpa: gargling"),                                           # heading
        row(drug="Triphala", dosage_form="Kwatha", dose="40 ml", anupana="Water",
            caption="Table 26.2: Medicines used for Yoni Prakshalana in Shweta Pradara"),
    ]
    for r in not_oral[:-1]:
        assert route_and_basis(r, rule) == (None, None), r.get("dosage_form")
    # a printed route always wins over the rule
    assert route_and_basis(not_oral[-1], rule) == ("Yoni Prakshalana", "source")


def test_route_basis_must_match_route() -> None:
    from pydantic import ValidationError

    from kb.schema import SourcedText

    with pytest.raises(ValidationError, match="route_basis"):
        SourcedText(text="3 gm", source_id="AYUSH_STG_2017", route="oral")
    with pytest.raises(ValidationError, match="route_basis"):
        SourcedText(text="3 gm", source_id="AYUSH_STG_2017", route_basis="rule")
    st = SourcedText(text="3 gm", source_id="AYUSH_STG_2017", route="oral", route_basis="rule")
    assert st.route_basis == "rule"


def test_misprinted_doses_are_suspect() -> None:
    from kb.extract.sources.ayush_stg import misprint

    for bad in ("5-2 gm", "l0-15 ml", "10 - 5 ml"):
        assert misprint(bad), bad
    for good in (".5-2 gm", "0.5-2 gm", "250 mg-1 gm", "1-2 Vati", "12–24 ml", "2 gm + 1 gm",
                 "400 to 500 ml (48 gm)", None):
        assert not misprint(good), good

"""Tests for kb/extract/sources/bd_tg_records.py on synthetic transcripts."""

from __future__ import annotations

from pathlib import Path

from kb.config import load_config
from kb.extract.llm_structurer import MedicineRow
from kb.extract.sources.bd_tg import UNCLEAR, PageTranscript, TGRow
from kb.extract.sources.bd_tg_records import build_bd_tg, dosage_type
from kb.registry import IdRegistry
from kb.schema import FormulationType
from tests.kb_fixtures import make_kb_tree


def row(**kw: str | bool | None) -> TGRow:
    base = {f: None for f in MedicineRow.model_fields}
    base.update(kw)
    return TGRow(**base)


def write_pages(root: Path, pages: list[PageTranscript]) -> None:
    folder = root / "processed" / "raw" / "BD_TG" / "transcribed"
    folder.mkdir(parents=True, exist_ok=True)
    for t in pages:
        (folder / f"p{t.pdf_page:04d}.json").write_text(t.model_dump_json(), encoding="utf-8")


def page(n: int, rows: list[TGRow], **kw) -> PageTranscript:
    return PageTranscript(pdf_page=n, printed_page=n + 1, transcriber="t",
                          has_medicine_table=bool(rows), rows=rows, **kw)


def build(tmp_path: Path, pages: list[PageTranscript]):
    cfg = load_config(make_kb_tree(tmp_path, {}), root=tmp_path)
    write_pages(tmp_path, pages)
    staged, stats = build_bd_tg(cfg, IdRegistry(cfg.registry))
    return {s.record.name if s.kind == "formulation" else "D:" + s.record.name_english: s
            for s in staged}, stats


def test_dosage_type() -> None:
    assert dosage_type("Churna", "x") is FormulationType.churna
    assert dosage_type("Tab/ Cap", "x") is FormulationType.vati
    assert dosage_type("Sy/liq", "Abhayarista") is FormulationType.arishta
    assert dosage_type("Sy/liq", "Usirasav") is FormulationType.asava
    assert dosage_type(UNCLEAR, "x") is FormulationType.other


def test_doses_per_disease_never_merged(tmp_path: Path) -> None:
    amoloki = "Amoloki (Emblica officinalis)"
    pages = [
        page(21, [row(disease="Hyper acidity", group="Single drugs", drug=amoloki,
                      part_used="fruits", dosage_form="Churna", dose="3-6 gm bd/tds", route="Oral",
                      contraindication="Not yet known")]),
        page(22, [row(disease="Indigestion", group="Single drugs", drug=amoloki,
                      dosage_form="Churna", dose="15-20 ml/3-6 gm bd", route="Oral",
                      dose_alignment="inferred")]),
    ]
    recs, stats = build(tmp_path, pages)
    f = recs[amoloki].record
    assert len(f.indications) == 2 and f.in_bd_official
    assert [(d.text, d.page, d.alignment) for d in f.dose] == [
        ("3-6 gm bd/tds", 22, "as_printed"), ("15-20 ml/3-6 gm bd", 23, "inferred")]
    assert {d.disease_id for d in f.dose} == set(f.indications)
    assert f.ingredients[0].raw_name == amoloki and f.ingredients[0].part == "fruits"
    assert [c.text for c in f.contraindications] == ["Not yet known"]
    assert stats["doses"] == 2


def test_unclear_and_route_conflict(tmp_path: Path) -> None:
    pages = [page(51, [
        row(disease="Firongo (Syphilis)", group="Single drugs", drug="Dhub grass",
            dosage_form=UNCLEAR, dose=UNCLEAR, route=UNCLEAR),
        row(disease="Firongo (Syphilis)", group="Compound drugs", drug="Gandhok malam",
            dosage_form="cream", dose="External use", route=None, route_conflict=True),
    ])]
    recs, stats = build(tmp_path, pages)
    dhub = recs["Dhub grass"]
    assert dhub.record.dose == [] and stats["doses_skipped_unclear"] == 1
    assert any("UNCLEAR" in f for f in dhub.flags)
    gm = recs["Gandhok malam"]
    d = gm.record.dose[0]
    assert d.route is None and d.route_conflict is True and gm.record.ingredients == []
    assert recs["D:Firongo (Syphilis)"].record.red_flag  # 'syphilis' -> std red flag


def test_hazards_suspect_and_reference_pages(tmp_path: Path) -> None:
    pages = [
        page(32, [row(disease="Bronchitis", group="Single drugs",
                      drug="Kuchila (Strychnos nux-vomica)", dose="100 ml churna",
                      dose_suspect=True)]),
        page(51, [row(disease="Firongo (Syphilis)", group="Single drugs",
                      drug="Apamarga (Achyranthes aspera)",
                      dose="15-20 ml + a little opium bd")]),
        PageTranscript(pdf_page=69, printed_page=70, transcriber="t", has_medicine_table=False,
                       display=False, reference_text="EMESIS ... Kapha"),
    ]
    recs, _ = build(tmp_path, pages)
    k = recs["Kuchila (Strychnos nux-vomica)"].record
    assert k.toxic and k.ingredients[0].toxic and k.dose[0].suspect
    a = recs["Apamarga (Achyranthes aspera)"].record
    assert a.practitioner_only and "opium" in a.hazard_ids
    assert not a.ingredients[0].practitioner_only  # opium is in the dose, not the drug name
    assert all("EMESIS" not in str(s.raw_text) for s in recs.values())


def test_route_and_ambiguous_alignment(tmp_path: Path) -> None:
    pages = [page(47, [
        row(disease="Scabies", group="Single drugs", drug="Neem oil", dosage_form="oil/oint",
            dose="Apply bd", route="TA", form_alignment="ambiguous"),
        row(disease="Scabies", group="Single drugs", drug="Haridra", dosage_form="Churna",
            dose="3 gm bd", route=UNCLEAR),
        row(disease="Scabies", group="Single drugs", drug="Dumar", dosage_form="Churna",
            dose="5 gm bd", route="OA", dose_alignment="ambiguous", dose_suspect=True),
    ])]
    recs, _ = build(tmp_path, pages)
    neem = recs["Neem oil"].record.dose[0]
    assert (neem.route, neem.alignment, neem.suspect) == ("TA", "ambiguous", True)
    assert recs["Haridra"].record.dose[0].route is None
    dumar = recs["Dumar"].record.dose[0]
    assert (dumar.route, dumar.alignment, dumar.suspect) == ("OA", "ambiguous", True)

"""Tests for kb/build.py: merge rules, and checks on the built KB files (skipped if absent)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from kb.build import merge_formulations
from kb.schema import BD_OFFICIAL_SOURCES, Disease, Formulation, Plant, SourcedText, SourceRef


def _rec(source: str, page: int | None, dose: str, **kw) -> Formulation:
    return Formulation(id="F0008", name=kw.pop("name", "Sanjivani Vati"),
                       sources=[SourceRef(source_id=source, page=page, raw_text_ref=f"{source}/x")],
                       dose=[SourcedText(text=dose, source_id=source, page=page)],
                       in_bd_official=source in BD_OFFICIAL_SOURCES, **kw)


def test_doses_are_never_merged_and_bd_source_names_the_record() -> None:
    bd = _rec("BD_TG", 30, "1-2 tab bd", name="Sanjibani bati")
    stg = _rec("AYUSH_STG_2017", 42, "1-2 Vati; After meal / thrice daily")
    kosha = _rec("KOSHA", None, "1-2 tablets twice daily", toxic=True,
                 hazard_ids=["aconitum_ferox"])
    m = merge_formulations([bd, stg, kosha])
    assert m.name == "Sanjibani bati" and "Sanjivani Vati" in m.name_variants
    assert [(d.source_id, d.text) for d in m.dose] == [
        ("BD_TG", "1-2 tab bd"), ("AYUSH_STG_2017", "1-2 Vati; After meal / thrice daily"),
        ("KOSHA", "1-2 tablets twice daily")]
    assert m.in_bd_official and m.toxic and m.hazard_ids == ["aconitum_ferox"]
    assert not merge_formulations([stg, kosha]).in_bd_official


KB = Path("data/processed/kb")


def _read(name: str) -> list[dict]:
    return [json.loads(line) for line in (KB / f"{name}.jsonl").open(encoding="utf-8")]


@pytest.mark.skipif(not (KB / "formulations.jsonl").exists(), reason="KB not built")
def test_built_kb_validates_and_keeps_the_safety_rules() -> None:
    forms = [Formulation.model_validate(r) for r in _read("formulations")]
    diseases = [Disease.model_validate(r) for r in _read("diseases")]
    plants = [Plant.model_validate(r) for r in _read("plants")]
    assert forms and diseases and plants
    ids = {d.id for d in diseases}
    for f in forms:
        cited = {s.source_id for s in f.sources}
        assert f.in_bd_official == bool(cited & BD_OFFICIAL_SOURCES)  # Indian-only: False
        assert set(f.indications) <= ids
        for st in [*f.dose, *f.anupana, *f.contraindications]:
            assert st.source_id in cited  # one source per entry, never merged
        keys = [(d.source_id, d.page, d.ref, d.disease_id, d.text) for d in f.dose]
        assert len(keys) == len(set(keys))
        if any(i.toxic for i in f.ingredients):
            assert f.toxic


@pytest.mark.skipif(not (KB / "formulations.jsonl").exists(), reason="KB not built")
def test_built_kb_sanjivani_vati_is_flagged_in_every_source() -> None:
    sanj = [Formulation.model_validate(r) for r in _read("formulations") if r["id"] == "F0008"]
    assert sanj and sanj[0].toxic and sanj[0].practitioner_only
    assert {s.source_id for s in sanj[0].sources} >= {"KOSHA", "AYUSH_STG_2017"}

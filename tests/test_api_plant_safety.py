"""What a plant page may show: hidden uses, page citations, linking errors and warnings."""

from __future__ import annotations

from pathlib import Path

import pytest

from backend.app.plant.lookup import (
    MEDICINE_NOTE,
    MEDICINE_USE,
    PlantLookup,
    load_use_flags,
    report,
)
from kb.safety.dose_display import METAL_DURATION_WARNING
from kb.safety.hazards import load_hazards
from kb.schema import Formulation, Plant
from kb.store import load_kb, make_kb

HIDDEN = ["abortifacient", "Purgative and Abortifacient", "emmenagogue", "eclampsia",
          "contraception", "ague and phthisis", "antitubercular", "malarial fever and diphtheria",
          "blood dysentery", "sclerosis of liver", "nephritis", "scorpion-sting",
          "dropsy and anasarca", "heart", "cardiac tonic", "Hrdroga (Heart disease)",
          "Ksaya (pthisis)", "Raktapitta (bleeding disorder)", "Sarpavisa", "cirorhosis",
          "embrayopathy", "delivery weakness", "Narcotic", "uterine sedative", "chest diseases",
          "hydrocele", "elephantiasis", "uterine stimulant", "gravid uterus", "filaria",
          "filariasis", "fever and filariasis"]
SHOWN = ["constipation", "heartburn", "cough and cold", "headache", "indigestion", "ringworm"]
BOOK = {"source_id": "APB_BD_V4", "page": 50, "raw_text_ref": "APB_BD_V4/p0050"}


def line(text: str, page: int) -> dict:
    return {"text": text, "source_id": "APB_BD_V4", "page": page}


@pytest.fixture(scope="module")
def lookup(tmp_path_factory) -> PlantLookup:
    groups = tmp_path_factory.mktemp("kb") / "groups.yaml"
    groups.write_text("version: 1\nreviewed: true\ngroups: []\n", encoding="utf-8")
    plants = [Plant(id="P0001", scientific_name="Lagerstroemia speciosa", sources=[BOOK],
                    therapeutic_uses=[line("Constipation.", 53)],
                    contraindications=[line("Not known.", 54)]),
              Plant(id="P0002", scientific_name="Cannabis sativa", sources=[BOOK]),
              Plant(id="P0003", scientific_name="Papaver somniferum", sources=[BOOK],
                    therapeutic_uses=[line("Cough.", 53)]),
              Plant(id="P0004", scientific_name="Coccinia grandis", sources=[BOOK],
                    therapeutic_uses=[line("High blood pressure.", 53)])]
    metal = next(h.id for h in load_hazards() if h.kind == "heavy_metal")
    preparations = [
        Formulation(id="F0001", name="Vanga Bhasma", type="bhasma", sources=[BOOK],
                    in_bd_official=True,
                    ingredients=[{"raw_name": "Vanga (Tin)", "plant_id": "P0002"}]),
        Formulation(id="F0002", name="Some Churna 5 gm", type="churna", sources=[BOOK],
                    in_bd_official=True,
                    heavy_metal=True, hazard_ids=[metal],
                    ingredients=[{"raw_name": "Arjuna", "plant_id": "P0001"}])]
    return PlantLookup(make_kb([], preparations, plants, groups_path=groups))


@pytest.mark.parametrize("use", HIDDEN)
def test_uses_that_need_a_doctor_are_hidden(lookup, use):
    assert lookup.needs_doctor(use)


@pytest.mark.parametrize("use", SHOWN)
def test_everyday_complaints_are_shown(lookup, use):
    assert not lookup.needs_doctor(use)


def test_the_researchers_report_matches_what_the_pages_show(lookup):
    text = report(lookup)
    assert "- hidden Papaver somniferum (APB_BD_V4, p. 53): Cough. [hazard warning]" in text
    assert "- SHOWN Lagerstroemia speciosa (APB_BD_V4, p. 53): Constipation." in text
    for plant in lookup.kb.plants.values():  # every line agrees with that plant's page
        page = lookup.record(plant.id, "en")
        for use in plant.therapeutic_uses:
            state = "SHOWN" if any(use.text == n.text for n in page.therapeutic_uses) else "hidden"
            assert f"- {state} {plant.scientific_name} " in text


def test_hiv_is_matched_as_a_word_only():
    flagged, _ = load_use_flags()
    assert flagged.search("HIV/AIDS") and flagged.search("in HIV")
    for use in ("Sandhivata (joint pain)", "shivering", "hives"):
        assert not flagged.search(use)


def test_each_line_cites_its_own_page(lookup):
    record = lookup.record("P0001", "en")
    assert record.therapeutic_uses[0].source_ref == "(APB_BD_V4, p. 53)"
    assert record.contraindications[0].source_ref == "(APB_BD_V4, p. 54)"
    assert record.disclaimer


def test_a_metal_name_is_not_a_plant_and_metals_carry_the_duration_warning(lookup):
    assert lookup.record("P0002", "en").formulations == []
    ref = lookup.record("P0001", "en").formulations[0]
    assert METAL_DURATION_WARNING in ref.warnings and "5 gm" not in ref.name


def test_a_hidden_species_shows_no_uses(lookup):
    record = lookup.record("P0003", "en")
    assert record.warnings and record.therapeutic_uses == [] and record.uses_withheld == 1


@pytest.mark.parametrize("use", ["diabetes", "antidiabetic", "Madhumeha", "hypoglycaemic",
                                 "hypoglycemic", "hyperglycaemia", "glycosuria", "hypertension",
                                 "hyper tension", "anti-hypertensive", "high blood pressure"])
def test_diabetes_and_blood_pressure_uses_are_recognised(use):
    assert MEDICINE_USE.search(use)


@pytest.mark.parametrize("lang", ["en", "bn"])
def test_the_medicine_note_goes_with_those_uses_only(lookup, lang):
    record = lookup.record("P0004", lang)
    assert record.therapeutic_uses and record.medicine_note == MEDICINE_NOTE[lang]
    assert lookup.record("P0001", lang).medicine_note is None  # constipation
    assert lookup.record("P0003", lang).medicine_note is None  # nothing shown


@pytest.mark.skipif(not Path("data/processed/kb/plants.jsonl").exists(), reason="KB not built")
def test_the_uses_the_review_found_are_hidden_in_the_built_kb():
    lookup = PlantLookup(load_kb())
    flagged, _ = load_use_flags()
    for plant in lookup.kb.plants.values():
        record = lookup.record(plant.id, "en")
        for note in (*record.traditional_uses, *record.therapeutic_uses):
            assert not flagged.search(note.text), (plant.id, note.text)

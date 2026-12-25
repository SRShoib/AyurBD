"""What a plant page may show: hidden uses, page citations, linking errors and warnings."""

from __future__ import annotations

from pathlib import Path

import pytest

from backend.app.plant.lookup import (
    MEDICINE_NOTE,
    MEDICINE_USE,
    PlantLookup,
    load_reassurance,
    load_use_flags,
    report,
    warnings_only,
)
from backend.app.rag import safety as S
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
          "filariasis", "fever and filariasis",
          "paralytic affections", "cardio-vascular diseases", "cardiotonic", "dyspnoea",
          "paludism", "leismoniasis", "anthrax", "jundice", "blenorrhagia", "gleet", "anuria",
          "navel-string infection", "inflammations of the lungs", "pleurisy", "marasmus",
          "fractured bone", "antidote", "alexiteric", "alexipharmic", "Visha", "Visaroga",
          "Kshaya", "post natal complaints", "post-natal indigestion", "galactagogue",
          "galactogogue", "gatactagogue", "lactagogue", "lactopenia", "night blindness",
          "delirium"]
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
                    contraindications=[line("Not known.", 54),
                                       line("Avoid in pregnancy.", 55)]),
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
    kb = make_kb([], preparations, plants, groups_path=groups)
    return PlantLookup(kb, allow_unreviewed=True)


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


@pytest.mark.parametrize(("entry", "left"), [
    ("It is safe during pregnancy and lactation", None),
    ("Adverse Effects: There is no known adverse effect.", None),
    ("Not known", None),
    ("Precautions: Generally recommended as safe; but precaution should be advised.",
     "Precautions: … but precaution should be advised."),
    ("Although it is safe to be taken in pregnancy, consult a physician first.",
     "… consult a physician first."),
    ("No known yet. But caution may be taken in diarrhea.",
     "But caution may be taken in diarrhea."),
    ("It is safe in food amounts. Latex may cause allergy.", "Latex may cause allergy."),
])
def test_reassurance_is_left_out_of_contraindications(entry, left):
    assert warnings_only(entry, load_reassurance()) == left


@pytest.mark.parametrize("warning", [
    "It is not safe in pregnancy.",
    "Artemisia is unsafe in pregnancy. It can stimulate uterine contractions.",
    "There is not enough known to know if it is safe when used as a medicine.",
    "The safety of taking larger amounts is unknown.",
    "The side effects of higher amounts of lemon are not known.",
    "Do not use in a high dose. It should not be used by lactating mothers.",
    "Internally it is poisonous. It is contraindicated in Diabetes and prior to surgery.",
    "Known allergy to the plants of the P. santalinus family.",
])
def test_warnings_are_shown_word_for_word(warning):
    assert warnings_only(warning, load_reassurance()) == warning


def test_a_page_and_the_report_drop_the_same_reassurance(lookup):
    page = lookup.record("P0001", "en")
    assert [n.text for n in page.contraindications] == ["Avoid in pregnancy."]
    text = report(lookup)
    left_out = text.split("## Contraindication entries left out or shortened")[1]
    assert "was: Not known." in left_out and "now: (not shown)" in left_out


@pytest.mark.parametrize("species", ["Atropa belladonna", "Croton tiglium", "Cannabis sativa",
                                     "Digitalis purpurea", "Nicotiana tabacum",
                                     "Nicotiana rustica", "Jatropha curcas",
                                     "Jatropha gossypifolia"])
def test_the_poisonous_plants_the_review_found_are_listed(species):
    _, hidden_species = load_use_flags()
    assert species.casefold() in hidden_species


def test_plant_pages_refuse_to_serve_on_an_unreviewed_safety_file(lookup, tmp_path, monkeypatch):
    unchecked = tmp_path / "flags.yaml"
    unchecked.write_text("reviewed: false\n", encoding="utf-8")
    monkeypatch.setattr(S, "PLANT_REVIEW_FILES", (unchecked,))
    with pytest.raises(S.NotReviewedError, match="flags.yaml"):
        PlantLookup(lookup.kb)
    assert PlantLookup(lookup.kb, allow_unreviewed=True).record("P0001", "en")


def test_the_use_flags_file_is_one_the_app_checks():
    assert S.USE_FLAGS_PATH in S.PLANT_REVIEW_FILES and S.USE_FLAGS_PATH in S.REVIEW_FILES


def test_each_line_cites_its_own_page(lookup):
    record = lookup.record("P0001", "en")
    assert record.therapeutic_uses[0].source_ref == "(APB_BD_V4, p. 53)"
    assert record.contraindications[0].source_ref == "(APB_BD_V4, p. 55)"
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
    lookup = PlantLookup(load_kb(), allow_unreviewed=True)
    flagged, _ = load_use_flags()
    for plant in lookup.kb.plants.values():
        record = lookup.record(plant.id, "en")
        for note in (*record.traditional_uses, *record.therapeutic_uses):
            assert not flagged.search(note.text), (plant.id, note.text)

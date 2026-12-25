"""Tests for toxic / heavy-metal hazards, the child caution and the dose display rules."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from kb.safety.dose_display import (
    CHILD_DOSE_MESSAGE,
    DOSE_LIMIT_MESSAGE,
    HEAVY_METAL_WARNING,
    METAL_DURATION_SOURCE,
    METAL_DURATION_WARNING,
    PRACTITIONER_ONLY_MESSAGE,
    SUSPECT_DOSE_MESSAGE,
    view_dose,
)
from kb.safety.hazards import find_hazards, load_hazards
from kb.safety.red_flags import load_cautions, load_red_flags, match_cautions, match_red_flags
from kb.schema import Formulation, Ingredient, SourcedText, SourceRef
from tests.kb_fixtures import dose_ctx

HAZARDS = load_hazards()
CAUTIONS = load_cautions()
FLAGS = load_red_flags()
DOSE = SourcedText(text="125 mg bd for 1-2 wks", source_id="BD_TG", page=39, route="OA",
                     route_basis="source")


def ids(name: str) -> set[str]:
    return {h.id for h in find_hazards(name, HAZARDS)}


def test_every_hazard_quotes_an_allowed_source() -> None:
    data = yaml.safe_load(Path("kb/safety/hazards.yaml").read_text(encoding="utf-8"))
    assert data["reviewed"] is True
    for kind in ("toxic", "heavy_metal"):
        for e in data[kind]:
            assert e["evidence"]
            for ev in e["evidence"]:
                assert ev["source_id"] in {"APB_BD_V4", "APB_BD_V5", "KOSHA", "BD_TG"}
                assert ev["quote"] and ev["raw_text_ref"]
    assert all(u["decision"] == "TODO user" for u in data["unsure"])


def test_hazard_names_match_whole_words() -> None:
    assert ids("Kuchila (Strychnos nux-vomica)") == {"strychnos_nux_vomica"}
    assert ids("Kuch (Abrus precatorius)") == {"abrus_precatorius"}
    assert ids("Shuddha Vatsanabha") == {"aconitum_ferox"}
    assert ids("Vatavidhwansan Rasa: Naga Bhasma, Vanga Bhasma") == {"naga_bhasma"}
    assert ids("Shuddha Haratala") == {"haratala"}
    assert ids("Kutajarista") == set() and ids("Tulshi (Ocimum sanctum)") == set()


def kinds(name: str) -> dict[str, str]:
    return {h.id: h.kind for h in find_hazards(name, HAZARDS)}


def test_researcher_decisions_are_separate_from_source_hazards() -> None:
    assert kinds("Dhutura (Datura alba)") == {"datura": "toxic"}
    assert kinds("Dhatura (Datura stramoniun) - Purified beej") == {"datura": "toxic"}
    assert kinds("Nibaron/ sarpagandha ghana") == {"sarpagandha": "practitioner_only"}
    assert kinds("15-20 ml + a little opium bd for 2-4 weeks") == {"opium": "practitioner_only"}
    assert kinds("Shuddha Parada") == {"parada": "practitioner_only"}
    assert kinds("Swarna sindur") == {"swarna_sindur": "practitioner_only"}
    assert kinds("Bhallataka (Semecrpus anacardiun)") == {"bhallataka": "practitioner_only"}
    assert kinds("Erando (Ricimus commumis)") == {"erando_oil": "dose_dependent"}
    for h in HAZARDS:
        assert h.decided_by == ("source" if h.kind in ("toxic", "heavy_metal") else "researcher")


def test_kupilu_is_kuchila_and_unsure_items_stay_unmatched() -> None:
    assert ids("Shuddha Kupilu") == {"strychnos_nux_vomica"}
    assert ids("Shomrazi oil/Gunj Oil") == set()  # no source links Gunj to Abrus
    assert ids("Manitkya ros") == ids("Manikko ros") == ids("Manikyo ras") == {"haratala"}
    assert ids("Purified Harital, Kuch & Raktachitamul") == {"haratala", "abrus_precatorius"}
    assert ids("Nirmali") == set()  # no flag (user decision)
    assert ids("Amaloki Rasayan/dasanga kwath") == set()  # Rasayan rule not applied by name


def test_researcher_entry_needs_decision(tmp_path: Path) -> None:
    bad = {"practitioner_only": [{"id": "x", "aliases": ["X"], "reason": "r"}]}
    p = tmp_path / "h.yaml"
    p.write_text(yaml.safe_dump(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="decided_by"):
        load_hazards(p)


def test_bad_hazard_file_rejected(tmp_path: Path) -> None:
    bad = {"toxic": [{"id": "x", "aliases": ["X"], "evidence": [
        {"source_id": "WIKIPEDIA", "quote": "x is toxic", "raw_text_ref": "w"}]}]}
    p = tmp_path / "h.yaml"
    p.write_text(yaml.safe_dump(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="evidence"):
        load_hazards(p)


@pytest.mark.parametrize("query", ["remedy for my 8 year old's cough", "my 12 yrs son has fever",
                                   "child cough syrup", "১০ বছরের ছেলের জ্বর"])
def test_child_5_15_caution(query: str) -> None:
    assert [c.id for c in match_cautions(query, CAUTIONS)] == ["child_5_15"]


def test_child_caution_is_not_a_red_flag() -> None:
    assert match_red_flags("remedy for my 8 year old's cough", FLAGS) == []
    assert "child_under_5" in match_red_flags("my 3 year old has a cough", FLAGS)
    assert match_cautions("my 35 year old brother", CAUTIONS) == []


def test_view_dose_rules() -> None:
    assert view_dose(DOSE, dose_ctx()).dose == "125 mg bd for 1-2 wks (BD_TG, p. 39)"
    v = view_dose(DOSE, dose_ctx(red_flags={"pregnancy_breastfeeding"}))
    assert not v.show_remedy and v.dose is None
    v = view_dose(DOSE, dose_ctx(toxic=True))
    assert v.show_remedy and v.dose is None and PRACTITIONER_ONLY_MESSAGE in v.messages[-1]
    v = view_dose(DOSE, dose_ctx(heavy_metal=True))
    assert v.dose is None and v.messages[0] == HEAVY_METAL_WARNING
    assert not view_dose(DOSE, dose_ctx(heavy_metal=True, cautions={"child_5_15"})).show_remedy
    v = view_dose(DOSE, dose_ctx(cautions={"child_5_15"}))
    assert v.show_remedy and v.dose is None and CHILD_DOSE_MESSAGE in v.messages[-1]
    v = view_dose(DOSE, dose_ctx(practitioner_only=True))
    assert v.dose is None and PRACTITIONER_ONLY_MESSAGE in v.messages[-1]
    assert not any("toxic" in m for m in v.messages)
    q = "Large dose of erando oil causes vomiting, colic toxic & severe pergation"
    v = view_dose(DOSE, dose_ctx(dose_dependent_quotes=(q,)))
    assert v.dose == "125 mg bd for 1-2 wks (BD_TG, p. 39)"
    assert v.messages == [f'{DOSE_LIMIT_MESSAGE} (source: "{q}")']
    v = view_dose(DOSE, dose_ctx(dose_dependent_quotes=(q,), cautions={"child_5_15"}))
    assert v.dose is None and CHILD_DOSE_MESSAGE in v.messages[-1]
    sus = SourcedText(text="2 tab tds/qbs", source_id="BD_TG", page=37, suspect=True)
    assert SUSPECT_DOSE_MESSAGE in " ".join(view_dose(sus, dose_ctx(toxic=True)).messages)


def test_schema_hazard_fields() -> None:
    ref = SourceRef(source_id="KOSHA", raw_text_ref="KOSHA#157")
    with pytest.raises(ValidationError, match="hazard_ids"):
        Ingredient(raw_name="Naga Bhasma", heavy_metal=True)
    ing = Ingredient(raw_name="Naga Bhasma", heavy_metal=True, hazard_ids=["naga_bhasma"])
    with pytest.raises(ValidationError, match="ingredient is heavy_metal"):
        Formulation(id="F0001", name="Vatavidhwansan Rasa", ingredients=[ing], sources=[ref])
    f = Formulation(id="F0001", name="Vatavidhwansan Rasa", ingredients=[ing], sources=[ref],
                    heavy_metal=True, hazard_ids=["naga_bhasma"])
    assert f.heavy_metal and not f.toxic
    po = Ingredient(raw_name="Shuddha Parada", practitioner_only=True, hazard_ids=["parada"])
    with pytest.raises(ValidationError, match="practitioner_only"):
        Formulation(id="F0002", name="Arogyavardhini Vati", ingredients=[po], sources=[ref])


def test_heavy_metal_always_shows_bd_tg_duration_note() -> None:
    v = view_dose(DOSE, dose_ctx(heavy_metal=True))
    assert METAL_DURATION_WARNING in v.messages and "BD_TG, p. 68" in METAL_DURATION_WARNING
    v = view_dose(DOSE, dose_ctx(heavy_metal=True, cautions={"child_5_15"}))
    assert not v.show_remedy and METAL_DURATION_WARNING in v.messages
    assert METAL_DURATION_WARNING not in view_dose(DOSE, dose_ctx()).messages
    p67 = Path("data/processed/kb/raw/BD_TG/transcribed/p0067.json")
    page = json.loads(p67.read_text(encoding="utf-8")) if p67.exists() else None
    if page:  # the quoted source text is really on that page (verbatim, as transcribed)
        assert METAL_DURATION_SOURCE["quote"] in page["page_note"]
        assert page["printed_page"] == METAL_DURATION_SOURCE["page"]


@pytest.mark.parametrize(("name", "hid", "kind"), [
    ("Shuddha Vishtinduka", "vishatinduka", "practitioner_only"),
    ("Vishatinduka Vati", "vishatinduka", "practitioner_only"),
    ("Vacha Churna", "vacha", "practitioner_only"),
    ("Malla Sindura", "malla_sindura", "practitioner_only"),
    ("Malla Naga Mishrana (Malla Sindoora 1 part , Naga Guti 1 part", "naga_bhasma", "heavy_metal"),
    ("Eranda Bija Kshira Paka", "eranda_seed", "practitioner_only"),
    ("Ahiphenasob", "opium", "practitioner_only"),
    ("Papaver somniferum", "opium", "practitioner_only"),
    ("Mahabhallataka Avaleha", "bhallataka", "practitioner_only"),
])
def test_phase2_close_hazard_entries(name: str, hid: str, kind: str) -> None:
    got = {(h.id, h.kind) for h in find_hazards(name, load_hazards())}
    assert (hid, kind) in got, got


def test_castor_oil_limit_not_applied_to_seeds_and_researcher_entries_marked() -> None:
    hz = load_hazards()
    assert {h.id for h in find_hazards("Eranda Bija Kshira Paka", hz)} == {"eranda_seed"}
    for h in hz:
        if h.id in ("vishatinduka", "vacha", "malla_sindura", "eranda_seed"):
            assert h.decided_by == "researcher"


@pytest.mark.parametrize(
    ("name", "hid", "kind"),
    [("Nerium indicum", "nerium_oleander", "toxic"),
     ("Nerium oleander", "nerium_oleander", "toxic"),
     ("Karaviradi Taila", "nerium_oleander", "toxic"),
     ("Karaveera", "nerium_oleander", "toxic"),
     ("রক্ত করবী", "nerium_oleander", "toxic"),
     ("Cascabela thevetia", "cascabela_thevetia", "practitioner_only"),
     ("Thevetia peruviana", "cascabela_thevetia", "practitioner_only"),
     ("Yellow Oleander", "cascabela_thevetia", "practitioner_only")],
)
def test_oleanders_are_hazards(name: str, hid: str, kind: str) -> None:
    found = {h.id: h.kind for h in find_hazards(name, load_hazards())}
    assert found.get(hid) == kind

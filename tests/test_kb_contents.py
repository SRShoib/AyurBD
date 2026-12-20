"""Metal and mineral preparations, and the sorted list of records without ingredients."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from kb.safety import contents as C
from kb.safety.dose_display import (
    BANGLA_MESSAGES,
    MINERAL_WARNING,
    localise,
    view_anupana,
    view_dose,
)
from kb.safety.hazards import load_hazards
from kb.schema import SourcedText
from tests.kb_fixtures import dose_ctx


def record(name: str, form: str = "vati", ingredients: list[str] = (), dose: str | None = None,
           hazards: list[str] = ()):
    return SimpleNamespace(
        id="F1", name=name, name_variants=[], names_bangla=[], type=SimpleNamespace(value=form),
        ingredients=[SimpleNamespace(raw_name=n) for n in ingredients], hazard_ids=list(hazards),
        heavy_metal=False, anupana=[],
        dose=[SimpleNamespace(text=dose)] if dose else [])


@pytest.mark.parametrize(
    "name",
    ["Vanga Bhasma", "Rasa Sindura", "Swarna sindur", "Shveta Parpati", "Dhatri louha", "Lohasava",
     "Punarnava mandura", "Sidha Makardwaj", "Rasa manikya", "Kasisadi tel", "Gandhak malam",
     "Ayaskriti", "Shankha Vati", "Praval Pishti", "Subarna basantamalati", "Shuddha Harital",
     "Sphatika Bhasma", "Silajit (rock exudation)", "Purified sulphur"],
)
def test_metal_and_mineral_names(name: str) -> None:
    assert C.is_mineral(record(name, "churna"), ingredients_complete=True)


@pytest.mark.parametrize(
    "name",
    ["Triphala Churna", "Shankhapushpi Churna", "Vasaka Swarasa", "Rasona kwath",
     "Brahma Rasayana", "Ashwagandha", "Gandhaprasarini", "Lohita chandana", "Lavanga Churna"],
)
def test_herbal_names_are_not_taken_for_minerals(name: str) -> None:
    assert not C.is_mineral(record(name, "churna", ["a", "b"]), ingredients_complete=True)


def test_bhasma_form_ingredient_text_and_hazard() -> None:
    assert C.is_mineral(record("Plain", "bhasma"), ingredients_complete=True)
    for ingredient in ("Shuddha Parada", "Naga (lead)", "Swarna (gold)", "Coper sulphet"):
        assert C.is_mineral(record("X Vati", ingredients=[ingredient]), ingredients_complete=True)
    assert C.is_mineral(record("Triphola kwath", "kvatha", dose="with purified cuso4 bhasma"),
                        ingredients_complete=True)
    assert C.is_mineral(record("Arogya bardhini", hazards=["parada"]), ingredients_complete=True)
    assert not C.is_mineral(record("X Vati", ingredients=["Saindhava lavana", "Yavakshara"]),
                            ingredients_complete=True)


def test_a_rasa_is_mineral_unless_its_whole_list_shows_otherwise() -> None:
    rasa = record("Icchabhedi Rasa", ingredients=["Haritaki"])
    assert C.is_mineral(rasa, ingredients_complete=False)
    assert not C.is_mineral(rasa, ingredients_complete=True)
    assert not C.is_mineral(record("Tulsi pata ras", "other"), ingredients_complete=False)


def test_metal_hazard_ids_exist_in_the_hazard_list() -> None:
    assert C.METAL_HAZARDS <= {h.id for h in load_hazards()}


def test_mineral_preparation_shows_no_dose_no_anupana_and_is_not_named_to_a_child() -> None:
    st = SourcedText(text="125 mg with honey", source_id="BD_TG", page=23, route="OA",
                     route_basis="source")
    view = view_dose(st, dose_ctx(mineral=True))
    assert view.show_remedy and view.dose is None
    assert any(m.startswith(MINERAL_WARNING) for m in view.messages)
    assert view_anupana(st, dose_ctx(mineral=True)) is None
    assert not view_dose(st, dose_ctx(mineral=True, cautions={"child_5_15"})).show_remedy


def test_warnings_have_a_bangla_wording_that_keeps_the_citation() -> None:
    cited = f"{MINERAL_WARNING} (BD_TG, p. 24)"
    assert localise(cited, "bn") == f"{BANGLA_MESSAGES[MINERAL_WARNING]} (BD_TG, p. 24)"
    assert localise(cited, "en") == cited and localise("something else", "bn") == "something else"


def test_only_single_plants_are_read_as_such(tmp_path) -> None:
    path = tmp_path / "sort.csv"
    path.write_text("record_id,name,class,reason\nF1,Neem oil,single_plant,x\n"
                    "F2,Upasam,borderline,y\n", encoding="utf-8")
    assert C.single_plants(path) == {("F1", "Neem oil")}
    path.write_text("record_id,name,class,reason\nF1,Neem oil,single,x\n", encoding="utf-8")
    with pytest.raises(ValueError, match="class of F1"):
        C.read_sort(path)

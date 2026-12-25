"""Tests for kb/normalize.py (name variants, hazard spread, plant links, disease vocabulary)."""

from __future__ import annotations

from kb.normalize import (
    link_ingredient,
    link_variants,
    normalize_disease,
    record_hazards,
    romanisation_only,
    spelling_variant,
    suffix_variant,
    with_hazards,
)
from kb.safety.hazards import load_hazards
from kb.safety.red_flags import load_red_flags
from kb.schema import Disease, Formulation, Ingredient, SourceRef
from kb.textnorm import translit_key

HAZARDS = load_hazards()


def test_pure_spelling_variants_link() -> None:
    for a, b in [("Chandramrut Rasa", "Chandrmrut Rasa"),
                 ("Arogyavardhini Vati", "Arogyvardhini Vati"),
                 ("Arogya Vardhini Vati", "Arogyavardhini Bati"),
                 ("Kalameghasob", "Kalomeghasob"), ("Sanjivani Vati", "Sanjivini Vati"),
                 ("Balarishta", "Bolarist"), ("Marichadi oil", "Maricadya Taila")]:
        assert spelling_variant(a, b), (a, b)


def test_different_formulations_do_not_link() -> None:
    for a, b in [("Ashwagandhadi Churna", "Aswagandha Churna"), ("Bolarist", "Babbularishta"),
                 ("Nagaradi Kwatha", "Nyagrodhadi Kwatha"),
                 ("Rasonadi Kwatha", "Rasnadi Kwatha"), ("Lavangadi Vati", "Lavanadi Vati"),
                 ("Pashanbheda Churna", "Pashanabhedadi Churna"),
                 ("Arogyavardhini Rasa", "Arogyavardhini Vati")]:
        assert not spelling_variant(a, b), (a, b)
    assert not romanisation_only("rasonadi", "rasnadi")


def test_suffix_variants_are_listed_not_linked() -> None:
    assert suffix_variant("Arogyavardhini Rasa", "Arogyavardhini Vati")
    assert suffix_variant("Chandraprabha Vati", "Chandraprabha Gutika")
    rep = link_variants({"F0001": {"Arogyavardhini Rasa"}, "F0002": {"Arogyavardhini Vati"},
                         "F0003": {"Arogyvardhini Vati"}}, {"merge": [], "never_merge": []})
    assert rep.alias == {"F0003": "F0002"}
    assert [(a, b) for a, _, b, _ in rep.suffix] in ([("F0001", "F0002")],
                                                      [("F0001", "F0003")],
                                                      [("F0001", "F0002"), ("F0001", "F0003")],
                                                      [("F0001", "F0003"), ("F0001", "F0002")])


def test_manual_never_merge_and_merge() -> None:
    names = {"F0001": {"Chandramrut Rasa"}, "F0002": {"Chandrmrut Rasa"},
             "F0003": {"Arogyavardhini Rasa"}, "F0004": {"Arogyavardhini Vati"}}
    rep = link_variants(names, {"merge": [["F0003", "F0004"]],
                                "never_merge": [["F0001", "F0002"]]})
    assert rep.alias == {"F0004": "F0003"}


def _f(source: str, ingredients: list[str], name: str = "Sanjivani Vati") -> Formulation:
    return Formulation(id="F0008", name=name, ingredients=[Ingredient(raw_name=i)
                                                           for i in ingredients],
                       sources=[SourceRef(source_id=source, page=None if source == "KOSHA"
                                          else 42, raw_text_ref=f"{source}#8")],
                       in_bd_official=False)


def test_sanjivani_vati_hazards_carry_across_sources() -> None:
    """KOSHA lists Vatsanabha and Bhallataka; the STG record of the same id has no
    ingredients. Both records end up flagged (most cautious wins)."""
    kosha = _f("KOSHA", ["Vidanga", "Shunthi", "Shuddha Vatsanabha", "Shuddha Bhallataka"])
    stg = _f("AYUSH_STG_2017", [])
    found = record_hazards(kosha, HAZARDS) | record_hazards(stg, HAZARDS)
    assert {"aconitum_ferox", "bhallataka"} <= found
    for rec in (kosha, stg):
        out = with_hazards(rec, set(found), HAZARDS)
        assert out.toxic and out.practitioner_only
        assert {"aconitum_ferox", "bhallataka"} <= set(out.hazard_ids)
    k = with_hazards(kosha, set(found), HAZARDS)
    assert [i.toxic for i in k.ingredients] == [False, False, True, False]


def test_ingredient_plant_links_need_an_explicit_name() -> None:
    sci = {"phyllanthus emblica": "P0001", "emblica officinalis": "P0001"}
    names = {"amalaki": {"P0001"}, "tulsi": {"P0002", "P0003"}}
    assert link_ingredient("Amoloki (Emblica officinalis)", sci, names) == ("P0001",
                                                                            "scientific name")
    assert link_ingredient("Tulsi leaf", sci, names) == (None, "ambiguous")
    assert link_ingredient("Shuddha Parada", sci, names) == (None, "mineral")


def test_name_variants_show_the_first_name_in_sorted_order() -> None:
    """A set has no fixed order, so the displayed spelling comes from the sorted names."""
    ids = {"F0001": {"Gulancha (Tinospora cordifolia)", "Gulancha ( Tinospora cordifolia)"},
           "F0002": {"Guloncha (Tinospora cordifolia)"}}
    auto = link_variants(ids, {"merge": [], "never_merge": []}).auto
    assert auto == [("F0001", "Gulancha ( Tinospora cordifolia)", "F0002",
                     "Guloncha (Tinospora cordifolia)")]


def test_metal_names_are_not_matched_to_plants() -> None:
    sci = {"aquilaria malaccensis": "P0700"}
    names = {translit_key("Loha"): {"P0700"}, translit_key("Vanga"): {"P0704"}}
    assert link_ingredient("Loha (Iron)", sci, names) == (None, "mineral")
    assert link_ingredient("Vanga (Tin)", sci, names) == (None, "mineral")
    # a printed scientific name still links: there the line does mean the plant
    assert link_ingredient("Loha (Aquilaria malaccensis)", sci, names) == ("P0700",
                                                                          "scientific name")


def test_disease_red_flag_and_grayu_mesh() -> None:
    d = Disease(id="D0001", name_ayurvedic="Jalodara", name_english="Ascites",
                sources=[SourceRef(source_id="AYUSH_STG_2017", page=34, raw_text_ref="x")])
    s2 = {"jalodar": [("Ascites", "D001201")]}
    out = normalize_disease(d, {}, s2, load_red_flags())
    assert out.red_flag and out.mesh_id == "D001201"

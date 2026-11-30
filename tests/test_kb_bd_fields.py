"""Tests for kb/bd_fields.py: Bangladesh fields and the suitability score."""

from __future__ import annotations

from kb.bd_fields import apply_bd_fields, plants_found_in_bd, suitability
from kb.schema import Formulation, Ingredient, Plant, SourcedText, SourceRef

TG = SourceRef(source_id="BD_TG", page=22, raw_text_ref="BD_TG/p0021")
APB = SourceRef(source_id="APB_BD_V4", page=50, raw_text_ref="APB_BD_V4/p0062")
MPBD = SourceRef(source_id="MPBD", raw_text_ref="u/1")
KOSHA = SourceRef(source_id="KOSHA", raw_text_ref="KOSHA#0")


def plant(pid: str, *srcs: SourceRef) -> Plant:
    return Plant(id=pid, scientific_name=f"Genus {pid.lower()}", found_in_bangladesh=True,
                 sources=list(srcs))


PLANTS = {"P0001": plant("P0001", APB, MPBD), "P0002": plant("P0002", APB),
          "P0003": plant("P0003", MPBD)}


def formulation(sources: list[SourceRef], ingredients: list[str | None], **kw) -> Formulation:
    ing = [Ingredient(raw_name=f"herb{i}", plant_id=p) for i, p in enumerate(ingredients)]
    f = Formulation(id="F0001", name="Test churna", ingredients=ing, sources=sources,
                    in_bd_official=any(s.source_id in {"BD_TG", "APB_BD_V4"} for s in sources),
                    **kw)
    return apply_bd_fields([f], PLANTS)[0]


def test_plants_found_fraction_counts_unlinked_ingredients() -> None:
    f = formulation([KOSHA], ["P0001", "P0002", "P0003", None, None])
    assert plants_found_in_bd(f, PLANTS) == 0.6
    assert formulation([KOSHA], []).plants_found_in_bd == 0.0


def test_bd_tg_formulation_full_score() -> None:
    f = formulation([TG, KOSHA], ["P0001", "P0002", "P0003", "P0001"], names_bangla=["ত্রিফলা"],
                    indications=["D0001"],
                    dose=[SourcedText(text="3 g bd", source_id="BD_TG", page=22,
                                      disease_id="D0001")])
    s = suitability(f, PLANTS, disease_id="D0001")
    assert s.score == 6 and s.recommendable and s.label == "Bangladesh recommendation"
    assert s.rules[0] == "+3 listed in BD_TG" and len(s.rules) == 3


def test_indian_only_is_for_information_even_with_points() -> None:
    f = formulation([KOSHA], ["P0001", "P0002", None])  # main plants in APB, 67% found
    s = suitability(f, PLANTS, disease_id="D0001")
    assert s.score == 3 and s.rules[0] == "+3 main plants are in APB_BD"
    assert not s.recommendable and s.label == "for information"
    assert s.rules[-1].startswith("only Indian sources")


def test_apb_listing_without_a_disease_is_for_information() -> None:
    f = formulation([APB, KOSHA], [None])
    s = suitability(f, PLANTS, disease_id="D0001")
    assert f.in_bd_official and not s.recommendable and s.rules[0] == "+3 listed in APB_BD_V4"


def test_no_rules_fire() -> None:
    s = suitability(formulation([KOSHA], ["P0003", None, None]), PLANTS, disease_id="D0001")
    assert s.score == 0 and not s.recommendable


def test_bd_recommendation_is_per_disease() -> None:
    """BD_TG lists it for hepatitis only: for obesity it is 'for information' (AYUSH dose)."""
    f = formulation([TG, KOSHA], [None], indications=["D0012", "D0063"],
                    dose=[SourcedText(text="250 mg bd", source_id="BD_TG", page=29,
                                      disease_id="D0012"),
                          SourcedText(text="250-500 mg", source_id="KOSHA", disease_id="D0063")])
    assert suitability(f, PLANTS, disease_id="D0012").recommendable
    s = suitability(f, PLANTS, disease_id="D0063")
    assert not s.recommendable and s.label == "for information"
    assert "not for this disease" in s.rules[-1]

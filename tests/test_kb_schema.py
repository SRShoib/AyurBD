"""Tests for kb/schema.py: the KB contract from docs/KB_SCHEMA.md."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from kb.schema import (
    Disease,
    Formulation,
    FormulationType,
    Ingredient,
    Plant,
    SourcedText,
    SourceRef,
    TraditionalUse,
    source_origin,
)

TG = {"source_id": "BD_TG", "page": 22, "raw_text_ref": "BD_TG/p0021"}
KOSHA = {"source_id": "KOSHA", "page": None, "raw_text_ref": "KOSHA#0"}


def formulation(**kw) -> Formulation:
    """A valid BD_TG formulation, with fields overridden by `kw`."""
    base = {
        "id": "F0001",
        "name": "Amlapittantak churna",
        "type": "churna",
        "indications": ["D0001"],
        "dose": [{"text": "3-6 gm bd for 2-4 wks", "source_id": "BD_TG", "page": 22,
                  "disease_id": "D0001"}],
        "in_bd_official": True,
        "sources": [TG],
    }
    base.update(kw)
    return Formulation.model_validate(base)


def test_origin_derived_from_source() -> None:
    assert source_origin("BD_TG") == "bangladesh"
    assert source_origin("MPBD") == "bangladesh"
    assert source_origin("AYUSH_STG_dermatological") == "india"
    assert SourceRef(**KOSHA).origin == "india"
    with pytest.raises(ValueError):
        source_origin("WIKIPEDIA")


def test_unknown_source_rejected() -> None:
    with pytest.raises(ValidationError):
        SourceRef(source_id="WEB", page=1, raw_text_ref="x")


def test_page_nullable_but_positive() -> None:
    assert SourceRef(**KOSHA).page is None
    with pytest.raises(ValidationError):
        SourceRef(source_id="BD_TG", page=0, raw_text_ref="BD_TG/p0000")


@pytest.mark.parametrize("bad", ["X0001", "P12", "p0001", ""])
def test_id_format(bad: str) -> None:
    with pytest.raises(ValidationError):
        Plant(id=bad, scientific_name="Centella asiatica", sources=[KOSHA])


def test_record_needs_a_source() -> None:
    with pytest.raises(ValidationError):
        Plant(id="P0001", scientific_name="Centella asiatica", sources=[])


def test_extra_fields_forbidden() -> None:
    with pytest.raises(ValidationError):
        Disease(id="D0001", name_english="anemia", sources=[TG], dose="x")


def test_disease_name_ayurvedic_optional() -> None:
    d = Disease(id="D0001", name_english="Hyper acidity", sources=[TG])
    assert d.name_ayurvedic is None and d.red_flag is False


def test_plant_with_traditional_use() -> None:
    ref = {"source_id": "MPBD", "raw_text_ref": "https://mpbd.cu.ac.bd/details.php?id=4"}
    p = Plant(id="P0001", scientific_name="Piper betle", names_bangla=["পান"],
              traditional_uses_bd=[TraditionalUse(ailment="cold", source=SourceRef(**ref))],
              found_in_bangladesh=True, sources=[ref])
    assert p.traditional_uses_bd[0].source.origin == "bangladesh"


def test_formulation_valid_and_roundtrip() -> None:
    f = formulation(names_bangla=["অম্লপিত্তান্তক চূর্ণ"],
                    ingredients=[Ingredient(raw_name="Amoloki", plant_id="P0003", part="fruit")])
    assert f.type is FormulationType.churna
    dumped = f.model_dump(mode="json")
    assert dumped["has_bangla_name"] is True
    assert Formulation.model_validate(dumped) == f


def test_has_bangla_name_is_computed_not_trusted() -> None:
    f = Formulation.model_validate({**formulation().model_dump(mode="json"),
                                    "has_bangla_name": True})
    assert f.has_bangla_name is False


def test_dose_must_cite_a_listed_source() -> None:
    with pytest.raises(ValidationError, match="not in sources"):
        formulation(dose=[{"text": "3-6 g", "source_id": "KOSHA"}])


def test_dose_disease_must_be_an_indication() -> None:
    with pytest.raises(ValidationError, match="not an indication"):
        formulation(dose=[{"text": "3-6 g", "source_id": "BD_TG", "disease_id": "D0002"}])


def test_doses_kept_per_source_never_merged() -> None:
    f = formulation(
        sources=[TG, KOSHA],
        dose=[{"text": "3-6 gm bd", "source_id": "BD_TG", "page": 22, "disease_id": "D0001"},
              {"text": "3-6 grams", "source_id": "KOSHA"}],
    )
    assert [d.source_id for d in f.dose] == ["BD_TG", "KOSHA"]
    with pytest.raises(ValidationError, match="duplicate dose"):
        formulation(dose=[{"text": "3 g", "source_id": "BD_TG"}] * 2)


def test_in_bd_official_must_match_sources() -> None:
    with pytest.raises(ValidationError, match="in_bd_official"):
        formulation(in_bd_official=False)
    with pytest.raises(ValidationError, match="in_bd_official"):
        Formulation(id="F0002", name="Triphala Churna", in_bd_official=True,
                    sources=[SourceRef(**KOSHA)])


def test_blank_text_rejected() -> None:
    with pytest.raises(ValidationError):
        SourcedText(text="  ", source_id="BD_TG")
    with pytest.raises(ValidationError):
        Ingredient(raw_name="")


def test_plants_found_in_bd_bounds() -> None:
    with pytest.raises(ValidationError):
        formulation(plants_found_in_bd=1.5)


def test_plant_sourced_fields_must_cite_listed_source() -> None:
    apb = {"source_id": "APB_BD_V4", "page": 3, "raw_text_ref": "APB_BD_V4/p0015"}
    p = Plant(id="P0001", scientific_name="Aquilaria malaccensis", sources=[apb],
              therapeutic_uses=[{"text": "Fever, bronchitis", "source_id": "APB_BD_V4", "page": 5}],
              posology=[{"text": "Powder 3-5 gm", "source_id": "APB_BD_V4", "page": 5}])
    assert p.posology[0].page == 5
    with pytest.raises(ValidationError, match="not in sources"):
        Plant(id="P0001", scientific_name="Aquilaria malaccensis", sources=[apb],
              posology=[{"text": "3 g", "source_id": "KOSHA"}])

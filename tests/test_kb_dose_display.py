"""Tests for kb/safety/dose_display.py (what the app may show for one sourced dose)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from kb.safety.dose_display import (
    CHILD_DOSE_MESSAGE,
    EXTERNAL_FORM_ROUTE_MESSAGE,
    EXTERNAL_ROUTE_MESSAGE,
    HOSPITAL_LEVEL_MESSAGE,
    INDIAN_SOURCE_MESSAGE,
    MIXED_ROUTE_MESSAGE,
    PRACTITIONER_ONLY_MESSAGE,
    RED_FLAG_MESSAGE,
    ROUTE_UNCLEAR_MESSAGE,
    SUSPECT_DOSE_MESSAGE,
    DoseContext,
    is_external_type,
    route_kind,
    view_anupana,
    view_dose,
)
from kb.schema import SourcedText
from tests.kb_fixtures import dose_ctx


def oral(**kw) -> SourcedText:
    base = {"text": "500 mg bd for 3-4 weeks", "source_id": "BD_TG", "page": 23,
            "route": "OA", "route_basis": "source"}
    return SourcedText(**{**base, **kw})


def test_context_has_no_defaults() -> None:
    with pytest.raises(TypeError):
        DoseContext()  # type: ignore[call-arg]
    import kb.safety.dose_display as dd
    assert not hasattr(dd, "display_dose")  # the unchecked shortcut is gone


def test_normal_dose_shown_with_source() -> None:
    v = view_dose(oral(), dose_ctx())
    assert v.dose == "500 mg bd for 3-4 weeks (BD_TG, p. 23)" and v.messages == []


def test_suspect_and_ambiguous_doses_never_shown() -> None:
    for st in (oral(text="500 ml bd/qds", suspect=True),
               oral(text="250-500 mg bd", alignment="ambiguous", suspect=True)):
        v = view_dose(st, dose_ctx())
        assert v.dose is None and SUSPECT_DOSE_MESSAGE in v.messages[-1]


def test_ambiguous_alignment_requires_suspect() -> None:
    with pytest.raises(ValidationError, match="ambiguous"):
        SourcedText(text="3 g", source_id="BD_TG", alignment="ambiguous")
    assert SourcedText(text="3 g", source_id="BD_TG", alignment="inferred").alignment == "inferred"


def test_red_flagged_disease_blocks_its_dose() -> None:
    st = oral(disease_id="D0057")
    v = view_dose(st, dose_ctx(red_flag_diseases={"D0057"}))
    assert not v.show_remedy and v.messages == [RED_FLAG_MESSAGE]
    assert view_dose(oral(disease_id="D0053"), dose_ctx(red_flag_diseases={"D0057"})).dose


def test_every_hiding_reason_is_reported() -> None:
    st = oral(suspect=True, care_level=2)
    v = view_dose(st, dose_ctx(practitioner_only=True, cautions={"child_5_15"}))
    text = " ".join(v.messages)
    for m in (SUSPECT_DOSE_MESSAGE, PRACTITIONER_ONLY_MESSAGE, HOSPITAL_LEVEL_MESSAGE,
              CHILD_DOSE_MESSAGE):
        assert m in text


def test_indian_source_label() -> None:
    st = SourcedText(text="3-6 g", source_id="AYUSH_STG_2017", page=20, care_level=1,
                     route="oral", route_basis="rule")
    v = view_dose(st, dose_ctx())
    assert v.dose is not None and INDIAN_SOURCE_MESSAGE in v.messages
    assert INDIAN_SOURCE_MESSAGE not in view_dose(oral(), dose_ctx()).messages


def test_route_kind() -> None:
    assert [route_kind(r) for r in ["OA", "O.A.", "Oral", "TA", "T.A", "OA/TA", "Douche",
                                    "v.supp.", "Oral/ Inhalation", None, ""]] == [
        "oral", "oral", "oral", "external", "external", "mixed", "external", "external",
        "mixed", "unknown", "unknown"]


def test_route_kind_stg_wording() -> None:
    assert route_kind("Orally") == "oral"
    assert route_kind("Drugs for internal usage:") == "oral"
    for ext in ("Drugs for local application:", "Yoni Prakshalana", "Can be used for Basti.",
                "Gentle gargling / thrice a day", "For Head / External application",
                "4-5 times as Pratimarsha Nasya", "Locally", "Gurgle twice", "Kavala",
                "Yoni Pichu", "Anjana", "Lepana – E/A", "b. Bahir Parimarjana Chikitsa"):
        assert route_kind(ext) == "external", ext
    for unknown in ("Twice a day", "Tab", "Pratimarsha", "International", "Tablet"):
        assert route_kind(unknown) != "external", unknown


def test_external_route_message_and_dose_still_shown() -> None:
    v = view_dose(oral(text="External use as per need", route="TA"), dose_ctx())
    assert v.dose.startswith("External use") and EXTERNAL_ROUTE_MESSAGE in v.messages
    mixed = view_dose(oral(route="O.A/T.A"), dose_ctx()).messages
    assert MIXED_ROUTE_MESSAGE in mixed and EXTERNAL_ROUTE_MESSAGE not in mixed


def test_empty_or_conflicting_route_is_unclear() -> None:
    for st in (SourcedText(text="3-6 gm bd", source_id="BD_TG", page=24),
               SourcedText(text="External use", source_id="BD_TG", page=47, route_conflict=True)):
        msgs = view_dose(st, dose_ctx()).messages
        assert ROUTE_UNCLEAR_MESSAGE in msgs and EXTERNAL_ROUTE_MESSAGE not in msgs


def test_route_conflict_needs_empty_route() -> None:
    with pytest.raises(ValidationError, match="route_conflict"):
        SourcedText(text="x", source_id="BD_TG", route="OA", route_basis="source",
                    route_conflict=True)


def test_hospital_care_level_hides_dose() -> None:
    def st(lvl: int) -> SourcedText:
        return SourcedText(text="750 mg", source_id="AYUSH_STG_2017", page=20, care_level=lvl,
                           route="Oral", route_basis="source")
    assert view_dose(st(1), dose_ctx()).dose is not None
    for lvl in (2, 3):
        v = view_dose(st(lvl), dose_ctx())
        assert v.show_remedy and v.dose is None and HOSPITAL_LEVEL_MESSAGE in v.messages[-1]


STAGING = Path("data/processed/kb/staging")


@pytest.mark.skipif(not STAGING.exists(), reason="staged KB not built")
def test_every_staged_printed_route_is_classified() -> None:
    """Every distinct route string printed in the staged sources maps to oral/external/mixed."""
    routes = set()
    for f in STAGING.glob("*.jsonl"):
        for line in f.open(encoding="utf-8"):
            r = json.loads(line)
            if r.get("kind") == "formulation":
                routes |= {d["route"] for d in r["record"]["dose"]
                           if d.get("route_basis") == "source"}
    unknown = sorted(r for r in routes if route_kind(r) == "unknown")
    assert not unknown, unknown


def test_unknown_route_hides_dose_of_external_type_preparations() -> None:
    st = SourcedText(text="10-15 ml", source_id="AYUSH_STG_2017", page=207, care_level=1)
    v = view_dose(st, dose_ctx(external_type=True))
    assert v.dose is None and EXTERNAL_FORM_ROUTE_MESSAGE in " ".join(v.messages)
    v = view_dose(st, dose_ctx(external_type=False))
    assert v.dose is not None and ROUTE_UNCLEAR_MESSAGE in v.messages
    printed = st.model_copy(update={"route": "TA", "route_basis": "source"})
    assert view_dose(printed, dose_ctx(external_type=True)).dose is not None


def test_is_external_type() -> None:
    assert is_external_type("Mahanarayana Taila", "taila", [])
    assert is_external_type("Gandhok malam", "other", ["cream/ oint"])
    assert is_external_type("Dashanga Lepa", "other", [])
    assert is_external_type("Menthol/eucalyptus vapour", "other", ["inhaler"])
    assert not is_external_type("Triphala Churna", "churna", ["Churna"])
    assert not is_external_type("Tailapakvi", "other", ["Tab"])


def test_toxic_drug_and_child_blocks_the_remedy() -> None:
    v = view_dose(oral(), dose_ctx(toxic=True, cautions={"child_5_15"}))
    assert not v.show_remedy and v.dose is None
    assert view_dose(oral(), dose_ctx(toxic=True)).show_remedy


def test_dose_text_names_external_use_when_no_route_is_printed() -> None:
    st = SourcedText(text="Inhelation as per requirement", source_id="BD_TG", page=34)
    v = view_dose(st, dose_ctx(external_type=True))
    assert EXTERNAL_ROUTE_MESSAGE in v.messages and ROUTE_UNCLEAR_MESSAGE not in v.messages
    assert v.dose is not None  # the route is known from the printed dose text
    assert is_external_type("Sharabindu tel", "other", [])
    assert is_external_type("Gandhok malam/dashanga prolep", "other", [])


def test_anupana_gate() -> None:
    from kb.safety.dose_display import view_anupana

    st = SourcedText(text="Honey", source_id="AYUSH_STG_2017", page=7, disease_id="D0057",
                     care_level=1)
    assert view_anupana(st, dose_ctx()) == "Honey (AYUSH_STG_2017, p. 7)"
    assert view_anupana(st, dose_ctx(red_flag_diseases={"D0057"})) is None
    assert view_anupana(st.model_copy(update={"care_level": 2}), dose_ctx()) is None
    assert view_anupana(st, dose_ctx(red_flags={"stroke"})) is None


def test_kosha_dose_cites_its_entry_number() -> None:
    st = SourcedText(text="3-6 grams", source_id="KOSHA", ref="KOSHA#53")
    v = view_dose(st, dose_ctx())
    assert v.dose == "3-6 grams (KOSHA #53)"


def test_mixed_route_on_external_type_hides_the_dose() -> None:
    st = SourcedText(text="5-10 ml", source_id="BD_TG", page=45, route="OA/TA",
                     route_basis="source")
    v = view_dose(st, dose_ctx(external_type=True))
    assert v.dose is None and MIXED_ROUTE_MESSAGE in v.messages
    assert EXTERNAL_FORM_ROUTE_MESSAGE in " ".join(v.messages)
    assert view_dose(st, dose_ctx(external_type=False)).dose is not None


def test_suspect_anupana_is_hidden() -> None:
    from kb.safety.dose_display import view_anupana
    from kb.schema import SourcedText
    from tests.kb_fixtures import dose_ctx

    st = SourcedText(text="honey", source_id="BD_TG", page=1, alignment="ambiguous", suspect=True)
    assert view_anupana(st, dose_ctx()) is None


@pytest.mark.parametrize(
    ("name", "form"),
    [("Laksmibilas/Naradya mahalakshmi bilas.", "other"), ("Tab Chanprabha", "other"),
     ("Tab. Lila bilash", "other"), ("Mohayogaraj/ Singhanad Gugulu", "other"),
     ("Punarnava mandura", "churna"), ("Tab. Kankayangurika", "other"),
     ("Subarna basantamalati", "other"), ("Panchamrita/Bijoy parpoti", "other"),
     ("Bhubaneswar", "vati")],
)
def test_compounds_found_by_the_second_safety_review(name: str, form: str) -> None:
    from kb.safety.dose_display import composition_unknown

    assert composition_unknown(name, has_ingredients=False, form=form)


def test_plain_preparations_are_not_taken_for_compounds() -> None:
    from kb.safety.dose_display import composition_unknown

    for name, form in (("Triphala Churna", "churna"), ("Dasamularishta", "arishta")):
        assert not composition_unknown(name, has_ingredients=False, form=form)


@pytest.mark.parametrize("why", [{"cautions": {"child_5_15"}}, {"composition_unknown": True},
                                 {"patient_incomplete": True}])
def test_anupana_is_hidden_where_the_dose_is(why: dict) -> None:
    st = SourcedText(text="1 tsp honey", source_id="BD_TG", page=24, route="oral",
                     route_basis="source")
    assert view_anupana(st, dose_ctx()) is not None
    assert view_anupana(st, dose_ctx(**why)) is None

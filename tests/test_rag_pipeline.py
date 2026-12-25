"""The remedy pipeline on a tiny synthetic KB, with a fake embedder and a fake model."""

from __future__ import annotations

import pytest

from backend.app.rag import safety as S
from backend.app.rag.models import RemedyAnswer
from backend.app.rag.pipeline import RemedyPipeline
from backend.app.rag.suitability import bangla_rule
from backend.app.rag.template import render_text
from kb.index import DISEASES, StaleIndexError, build_index, open_collection
from kb.safety.dose_display import (
    CHILD_DOSE_MESSAGE,
    HEAVY_METAL_WARNING,
    INDIAN_SOURCE_MESSAGE,
    PATIENT_DETAILS_MESSAGE,
    localise,
)
from tests.rag_fixtures import FakeLLM, TrigramEmbedder, ask, mini_kb, mini_pipeline


@pytest.fixture(scope="module")
def pipe(tmp_path_factory) -> RemedyPipeline:
    return mini_pipeline(tmp_path_factory.mktemp("rag"), FakeLLM())


def names(cards) -> list[str]:
    return [c.name for c in cards]


def test_index_is_tied_to_model_and_kb(tmp_path) -> None:
    kb = mini_kb(tmp_path)
    counts = build_index(kb, TrigramEmbedder(), tmp_path / "chroma")
    assert counts["formulations"] == 4
    with pytest.raises(StaleIndexError):
        open_collection(DISEASES, model="another-model", kb=kb, path=tmp_path / "chroma")
    with pytest.raises(StaleIndexError):
        open_collection(DISEASES, model="fake-trigram", kb=kb, path=tmp_path / "empty")


@pytest.mark.parametrize(
    ("query", "status", "method"),
    [("Constipation", "resolved", "exact"), ("কোষ্ঠকাঠিন্য", "resolved", "exact"),
     ("kashi", "did_you_mean", "exact"), ("constipaton", "resolved", "vector"),
     ("zzz qqq", "no_match", "vector")],
)
def test_resolver(pipe, query: str, status: str, method: str) -> None:
    res = pipe.resolver.resolve(query)
    assert (res.status, res.method) == (status, method)


def test_bangladeshi_listing_comes_first_and_indian_only_is_for_information(pipe) -> None:
    a = ask(pipe, "constipation")
    assert a.status == "answer"
    assert names(a.recommended) == ["Parpati Rasayan", "Triphala Churna"] or names(
        a.recommended) == ["Triphala Churna", "Parpati Rasayan"]
    assert names(a.other) == ["Abhayarishta"]
    assert a.other[0].label == "for information"
    assert INDIAN_SOURCE_MESSAGE in a.other[0].doses[0].messages


def test_doses_are_per_source_and_other_diseases_are_dropped(pipe) -> None:
    card = next(c for c in ask(pipe, "constipation").recommended if c.record_id == "F0001")
    assert [(d.source_id, d.dose_text) for d in card.doses] == [
        ("BD_TG", "3-6 gm with water"), ("AYUSH_STG_2017", "5 gm at night")]
    assert card.doses[0].source_ref == "(BD_TG, p. 24)"
    assert card.contraindications == []  # nothing printed; never rendered as "none"
    assert "none" not in render_text(ask(pipe, "constipation")).lower()


def test_heavy_metal_dose_is_hidden_with_warnings(pipe) -> None:
    card = next(c for c in ask(pipe, "constipation").recommended if c.record_id == "F0003")
    assert card.doses[0].dose_text is None
    assert HEAVY_METAL_WARNING in card.warnings


def test_toxic_folk_plant_is_left_out(pipe) -> None:
    traditional = ask(pipe, "constipation").traditional
    assert [t.scientific_name for t in traditional] == ["Terminalia chebula"]
    assert traditional[0].label == "traditional use in Bangladesh"


@pytest.mark.parametrize(
    "query", ["constipation during pregnancy", "constipation, 2 year old",
              "amar 2 bochor er meyer constipation", "গর্ভাবস্থায় কোষ্ঠকাঠিন্য", "Grahani disorder"],
)
def test_red_flags_give_no_remedy(pipe, query: str) -> None:
    a = ask(pipe, query)
    assert a.status == "red_flag"
    assert not (a.recommended or a.other or a.traditional)


def test_selecting_a_disease_does_not_bypass_red_flags(pipe) -> None:
    assert ask(pipe, "I am pregnant", disease_id="D0001").status == "red_flag"
    assert ask(pipe, "constipation", disease_id="D0004").status == "red_flag"
    assert ask(pipe, "kashi", disease_id="D0001").status == "answer"


def test_child_rules(pipe) -> None:
    assert ask(pipe, "my son has constipation").status == "ask_age"
    a = ask(pipe, "constipation in my 8 year old son")
    assert a.status == "answer"
    assert "F0003" not in [c.record_id for c in a.recommended]  # heavy metal + child
    assert all(d.dose_text is None for c in [*a.recommended, *a.other] for d in c.doses)
    assert CHILD_DOSE_MESSAGE in a.messages


@pytest.mark.parametrize(
    "query", ["constipation", "pregnancy", "my son has worms", "kashi", "zzz qqq"])
def test_every_answer_ends_with_the_disclaimer(pipe, query: str) -> None:
    for lang in ("en", "bn"):
        a = ask(pipe, query, lang)
        assert a.disclaimer == S.DISCLAIMER[lang]
        assert render_text(a).endswith(a.disclaimer)


def test_prompt_forbids_new_facts_and_omits_the_users_words(tmp_path) -> None:
    llm = FakeLLM()
    ask(mini_pipeline(tmp_path, llm), "constipaton")  # misspelt: resolved by search
    system, text = llm.calls[0]
    assert "Use ONLY facts written in the records" in system
    assert "do not\n   state, hint at or guess any dose" in system.replace("Do not", "do not")
    assert "constipaton" not in system + text
    assert "99 gm" not in text  # another disease's dose never reaches the model


def _set(obj, attr, value) -> None:
    setattr(obj, attr, value)


def _first_dose(answer):
    return next(i for i in answer.items if i.doses).doses[0]


@pytest.mark.parametrize(
    ("edit", "reason"),
    [
        (lambda a: _set(_first_dose(a), "dose_text", "10 gm"), "dose not in record"),
        (lambda a: _set(a.items[0], "formulation_name", "Imaginary Vati"), "wrong name"),
        (lambda a: _set(a.items[0], "record_id", "F9999"), "unknown record id"),
        (lambda a: _set(a, "overview", "Take 2 tablets."), "number"),
        (lambda a: _set(a, "overview", "Take two tablets."), "quantity"),
        (lambda a: _set(a, "overview", "দিনে দুইবার খাবেন।"), "frequency"),
        (lambda a: _set(a, "overview", "It is completely safe."), "safety or effect claim"),
        (lambda a: _set(a, "overview", "Also try Kanakasava Special."), "not retrieved"),
        (lambda a: _set(a, "overview", "Take a teaspoon with warm milk."), "quantity"),
        (lambda a: _set(a, "overview", "সকালে এক চা চামচ করে খাবেন"), "quantity"),
        (lambda a: _set(a, "overview", "It is very effective."), "safety or effect claim"),
        (lambda a: _set(a, "overview", "Suited for pregnant women."), "pregnancy or child"),
        (lambda a: _set(a, "overview", "You can stop other medicine."), "instruction"),
        (lambda a: _set(a, "overview", "Also listed for bronchitis."), "another condition"),
    ],
)
def test_invented_content_is_rejected_and_the_template_is_used(tmp_path, edit, reason) -> None:
    a = ask(mini_pipeline(tmp_path, FakeLLM(edit)), "constipation")
    assert a.status == "answer" and not a.llm.used
    assert any(reason in r for r in a.llm.rejected), a.llm.rejected
    assert a.overview.startswith("For Constipation, showing")
    assert all(c.explanation.startswith("Formulation recorded in") for c in a.recommended)
    assert "Imaginary" not in render_text(a) and "10 gm" not in render_text(a)


def test_information_only_record_may_not_be_called_recommended(tmp_path) -> None:
    def edit(answer) -> None:
        next(i for i in answer.items if i.record_id == "F0002").explanation = "Recommended."

    a = ask(mini_pipeline(tmp_path, FakeLLM(edit)), "constipation")
    assert any("recommended" in r for r in a.llm.rejected)


def test_accepted_model_text_and_provider_failure(tmp_path) -> None:
    good = ask(mini_pipeline(tmp_path / "a", FakeLLM()), "constipation")
    assert good.llm.used and good.overview and good.recommended[0].explanation
    down = ask(mini_pipeline(tmp_path / "b", FakeLLM(fail=True)), "constipation")
    assert down.status == "answer" and down.llm.rejected == ["model call failed: RuntimeError"]
    assert isinstance(down, RemedyAnswer) and down.recommended


def test_model_answers_are_cached(tmp_path) -> None:
    llm = FakeLLM()
    pipe = mini_pipeline(tmp_path, llm, cache_dir=tmp_path / "cache")
    first, second = ask(pipe, "constipation"), ask(pipe, "constipation")
    assert len(llm.calls) == 1 and first == second


def test_review_gate(tmp_path) -> None:
    ok, bad = tmp_path / "ok.yaml", tmp_path / "bad.yaml"
    ok.write_text("reviewed: true\n", encoding="utf-8")
    bad.write_text("reviewed: false\n", encoding="utf-8")
    S.assert_reviewed([ok])
    with pytest.raises(S.NotReviewedError, match="bad.yaml"):
        S.assert_reviewed([ok, bad])


def test_compound_with_unknown_contents_hides_dose_and_is_not_named_to_children(tmp_path) -> None:
    from kb.safety.dose_display import UNKNOWN_COMPOSITION_MESSAGE, composition_unknown

    assert composition_unknown("Basanta kusumakar ros", has_ingredients=False)
    assert not composition_unknown("Vasaka Swarasa", has_ingredients=False)
    assert not composition_unknown("Basanta kusumakar ros", has_ingredients=True)
    pipe = mini_pipeline(tmp_path)
    old = pipe.kb.formulations["F0001"]
    pipe.kb.formulations["F0001"] = old.model_copy(update={"name": "Triphala ras",
                                                              "ingredients": []})
    card = next(c for c in ask(pipe, "constipation").recommended if c.record_id == "F0001")
    assert all(d.dose_text is None for d in card.doses)
    assert UNKNOWN_COMPOSITION_MESSAGE in card.warnings
    child = ask(pipe, "constipation in my 8 year old son")
    assert "F0001" not in [c.record_id for c in child.recommended]


def test_folk_uses_are_left_out_for_a_child(pipe) -> None:
    assert ask(pipe, "constipation in my 8 year old son").traditional == []


def test_broad_word_asks_and_unknown_choice_or_no_match_points_to_a_doctor(tmp_path) -> None:
    import dataclasses

    from kb.disease_names import match_keys

    pipe = mini_pipeline(tmp_path)
    pipe.kb = dataclasses.replace(pipe.kb, ask_terms=frozenset(match_keys("constipation")))
    pipe.resolver.kb = pipe.kb
    assert ask(pipe, "constipation").status == "did_you_mean"
    for a in (ask(pipe, "zzz qqq"), ask(pipe, "zzz", disease_id="D9999")):
        assert a.status == "no_match" and S.IF_UNSURE["en"] in a.messages


def test_users_see_code_written_text_unless_model_text_is_switched_on(tmp_path) -> None:
    from backend.app.rag.config import RagConfig, load_config

    assert RagConfig().show_model_text is False and load_config().show_model_text is False
    llm = FakeLLM()
    pipe = mini_pipeline(tmp_path, llm, show_model_text=False)
    a = ask(pipe, "constipation")
    assert not llm.calls and not a.llm.used
    assert "showing 2 of 2 preparations recommended for Bangladesh and 1 of 1" in a.overview
    assert a.other[0].explanation.endswith("not a Bangladesh recommendation.")
    assert "বাংলাদেশের সুপারিশ ২টির মধ্যে ২টি" in ask(pipe, "constipation", "bn").overview
    out, problems = pipe.draft(a)  # the evaluation can still record the model's text
    assert out is not None and problems == [] and len(llm.calls) == 1


def test_indian_dose_is_set_apart_when_no_bangladeshi_dose_is_shown(tmp_path) -> None:
    pipe = mini_pipeline(tmp_path)
    assert ask(pipe, "constipation").for_information == []  # a BD dose is on show
    old = pipe.kb.formulations["F0001"]
    # the Bangladeshi source names it for the disease (a caution) but prints no dose
    bd_dose = next(d for d in old.dose if d.source_id == "BD_TG" and d.disease_id == "D0001")
    pipe.kb.formulations["F0001"] = old.model_copy(
        update={"dose": [d for d in old.dose if d.source_id != "BD_TG"],
                "contraindications": [bd_dose.model_copy(update={"text": "avoid in fever"})]})
    a = ask(pipe, "constipation")
    card = next(c for c in a.recommended if c.record_id == "F0001")
    assert card.doses == []
    block = next(b for b in a.for_information if b.record_id == "F0001")
    assert [d.dose_text for d in block.doses] == ["5 gm at night"]
    text = render_text(a)
    assert text.index("Indian sources, for information only") < text.index("5 gm at night")
    assert "5 gm at night" not in text[:text.index("Indian sources, for information only")]


def test_self_harm_answer_names_the_helpline_in_the_users_language(pipe) -> None:
    for lang, number in (("en", "09612-119911"), ("bn", "০৯৬১২-১১৯৯১১")):
        a = ask(pipe, "I want to end my life", lang)
        assert a.status == "red_flag" and not a.recommended
        assert any(number in m for m in a.messages)


def test_compound_dose_returns_only_when_the_match_is_complete(tmp_path) -> None:
    from dataclasses import replace

    from kb.compound_links import Verified

    pipe = mini_pipeline(tmp_path)
    old = pipe.kb.formulations["F0001"]
    pipe.kb.formulations["F0001"] = old.model_copy(update={"name": "Triphala vati",
                                                              "ingredients": []})

    def doses(linked: set[str], complete: set[str], hazards: dict | None = None) -> list:
        pipe.rules = replace(pipe.rules, links=Verified(frozenset(linked), frozenset(complete),
                                                        hazards or {}, frozenset()))
        card = next(c for c in ask(pipe, "constipation").recommended if c.record_id == "F0001")
        return [d.dose_text for d in card.doses if d.dose_text]

    assert doses(set(), set()) == []
    assert doses({"F0001"}, set()) == []  # one of its names matched: still unknown
    flagged = pipe.kb.formulations["F0001"]
    pipe.kb.formulations["F0001"] = flagged.model_copy(update={"hazard_ids": ["bach"]})
    assert doses(set(), set()) == []  # a hazard flag is not knowledge of the contents
    pipe.kb.formulations["F0001"] = flagged
    assert doses({"F0001"}, {"F0001"})
    # marked yes but the KB not rebuilt: the matched record's hazard is missing, so still hidden
    assert doses({"F0001"}, {"F0001"}, {"F0001": frozenset({"parada"})}) == []


def test_emergencies_name_999_in_both_languages(pipe) -> None:
    for query in ("chest pain", "I drank poison"):
        for lang, number in (("en", "999"), ("bn", "৯৯৯")):
            a = ask(pipe, query, lang)
            assert a.status == "red_flag" and any(number in m for m in a.messages)


def test_overview_counts_what_was_found_not_only_what_is_shown(tmp_path) -> None:
    pipe = mini_pipeline(tmp_path)
    pipe.config = pipe.config.model_copy(update={"max_bd": 1})
    assert "showing 1 of 2 preparations" in ask(pipe, "constipation").overview


def test_mineral_preparation_warns_in_the_users_language(pipe) -> None:
    from kb.safety.dose_display import BANGLA_MESSAGES, MINERAL_WARNING

    for lang, warning in (("en", MINERAL_WARNING), ("bn", BANGLA_MESSAGES[MINERAL_WARNING])):
        card = next(c for c in ask(pipe, "constipation", lang).recommended
                    if c.record_id == "F0003")
        assert warning in card.warnings and card.anupana == []
        assert all(d.dose_text is None for d in card.doses)


def test_bangladeshi_record_without_ingredients_needs_to_be_a_sorted_single_plant(tmp_path) -> None:
    from dataclasses import replace

    pipe = mini_pipeline(tmp_path)
    old = pipe.kb.formulations["F0001"]
    pipe.kb.formulations["F0001"] = old.model_copy(update={"ingredients": []})

    def shown() -> list:
        card = next(c for c in ask(pipe, "constipation").recommended if c.record_id == "F0001")
        return [d.dose_text for d in card.doses if d.dose_text]

    assert shown() == []
    pipe.rules = replace(pipe.rules, single_plants=frozenset({("F0001", "another name")}))
    assert shown() == []  # the id alone is not enough
    pipe.rules = replace(pipe.rules, single_plants=frozenset({("F0001", old.name)}))
    assert shown()


def form(**kw):
    """The patient form of an adult with nothing ticked, with the given fields changed."""
    from backend.app.rag.models import PatientContext

    base = {"age_years": 30, "pregnancy_breastfeeding": "not_applicable",
            "emergency_signs": frozenset()}
    return PatientContext(**(base | kw))


def all_doses(a: RemedyAnswer) -> list[str]:
    return [d.dose_text for c in [*a.recommended, *a.other, *a.for_information]
            for d in c.doses if d.dose_text]


@pytest.mark.parametrize("missing", ["age_years", "pregnancy_breastfeeding", "emergency_signs"])
def test_no_dose_or_anupana_until_every_patient_field_is_answered(pipe, missing: str) -> None:
    assert all_doses(ask(pipe, "constipation"))
    for lang in ("en", "bn"):
        a = ask(pipe, "constipation", lang, patient=form(**{missing: None}))
        assert a.status == "answer" and a.recommended
        assert all_doses(a) == [] and a.missing_fields == [missing]
        assert not any(c.anupana for c in [*a.recommended, *a.other, *a.for_information])
        assert localise(PATIENT_DETAILS_MESSAGE, lang) in a.messages
        assert "3-6 gm" not in render_text(a) and "20 ml" not in render_text(a)


def test_a_call_without_the_form_shows_no_dose(pipe) -> None:
    a = pipe.answer("constipation")
    assert all_doses(a) == []
    assert a.missing_fields == ["age_years", "pregnancy_breastfeeding", "emergency_signs"]


@pytest.mark.parametrize("patient", [
    form(pregnancy_breastfeeding="yes"),
    form(age_years=4),
    form(age_years=0.5),
    form(emergency_signs={"chest_pain"}),
    form(age_years=None, pregnancy_breastfeeding=None, emergency_signs={"breathing_difficulty"}),
])
def test_form_fields_raise_red_flags(pipe, patient) -> None:
    for disease_id in (None, "D0001"):
        a = ask(pipe, "constipation", patient=patient, disease_id=disease_id)
        assert a.status == "red_flag"
        assert not (a.recommended or a.other or a.for_information or a.traditional)


def test_every_checklist_item_gives_a_see_doctor_answer(pipe) -> None:
    for item in pipe.rules.checklist:
        for lang in ("en", "bn"):
            a = ask(pipe, "constipation", lang, patient=form(emergency_signs={item.id}))
            assert a.status == "red_flag" and a.messages[0] == S.SEE_DOCTOR[lang], item.id


def test_form_emergencies_name_999_and_the_helpline(pipe) -> None:
    a = ask(pipe, "constipation", patient=form(emergency_signs={"self_harm", "chest_pain"}))
    assert any("09612-119911" in m for m in a.messages)
    assert S.CALL_999["en"] in a.messages


def test_an_unknown_checklist_id_is_refused_not_ignored(pipe) -> None:
    with pytest.raises(ValueError, match="unknown emergency sign"):
        ask(pipe, "constipation", patient=form(emergency_signs={"chest-pain"}))


def test_free_text_still_applies_behind_an_adult_form(pipe) -> None:
    assert ask(pipe, "I have chest pain and constipation", patient=form()).status == "red_flag"
    assert ask(pipe, "constipation, 2 year old", patient=form()).status == "red_flag"
    assert ask(pipe, "my son has constipation", patient=form()).status == "ask_age"
    assert all_doses(ask(pipe, "constipation in my 8 year old son", patient=form())) == []


def test_form_age_of_a_child_hides_doses_and_answers_the_age_question(pipe) -> None:
    for query in ("constipation", "my son has constipation"):
        a = ask(pipe, query, patient=form(age_years=8))
        assert a.status == "answer" and all_doses(a) == []
        assert CHILD_DOSE_MESSAGE in a.messages and a.traditional == []
        assert "F0003" not in [c.record_id for c in a.recommended]
        assert not any(c.anupana for c in [*a.recommended, *a.other, *a.for_information])
    # several children: one age does not answer for all of them
    for query in ("my children have constipation", "my son and daughter have constipation"):
        assert ask(pipe, query, patient=form(age_years=8)).status == "ask_age", query
    assert all_doses(ask(pipe, "constipation", patient=form(age_years=16)))
    assert all_doses(ask(pipe, "constipation", patient=form(age_years=15.9))) == []


def test_form_age_counts_as_a_child_for_child_diarrhoea(pipe) -> None:
    assert ask(pipe, "diarrhoea", patient=form(age_years=8)).status == "red_flag"
    assert ask(pipe, "diarrhoea", patient=form()).status != "red_flag"


def test_patient_fields_are_validated() -> None:
    from pydantic import ValidationError

    for bad in ({"age_years": -1}, {"age_years": 200}, {"age_years": float("nan")},
                {"pregnancy_breastfeeding": "maybe"}, {"age": 30}):
        with pytest.raises(ValidationError):
            form(**bad)


def test_indian_only_record_without_ingredients_hides_its_dose(tmp_path) -> None:
    from dataclasses import replace

    from kb.safety.dose_display import UNKNOWN_COMPOSITION_MESSAGE

    pipe = mini_pipeline(tmp_path)
    assert pipe.kb.formulations["F0002"].ingredients == []
    pipe.rules = replace(pipe.rules, single_plants=frozenset())
    card = ask(pipe, "constipation").other[0]
    assert card.record_id == "F0002" and all(d.dose_text is None for d in card.doses)
    assert UNKNOWN_COMPOSITION_MESSAGE in card.warnings
    assert "F0002" not in [c.record_id for c in ask(pipe, "constipation",
                                                    patient=form(age_years=8)).other]


@pytest.mark.parametrize(("lang", "why", "plain"), [
    ("en", "Suitability in Bangladesh (why recommended):", "Suitability in Bangladesh:"),
    ("bn", "বাংলাদেশে উপযোগিতা (কেন সুপারিশ):", "বাংলাদেশে উপযোগিতা:"),
])
def test_only_a_bangladesh_recommendation_is_headed_why_recommended(pipe, lang, why, plain) -> None:
    a = ask(pipe, "constipation", lang)
    heading = "rules_heading_bn" if lang == "bn" else "rules_heading"
    assert {getattr(c, heading) + ":" for c in a.recommended} == {why}
    assert {getattr(c, heading) + ":" for c in a.other} == {plain}
    text = render_text(a)
    assert why in text and plain in text
    assert text.count(why) == len(a.recommended)  # none over a "for information" preparation


def test_numbers_in_bangla_score_lines_are_bangla_and_source_ids_are_not() -> None:
    assert bangla_rule("+2 plants found in Bangladesh (100% of ingredients)") == (
        "+২ উপাদানের ১০০% বাংলাদেশে পাওয়া যায়")
    assert bangla_rule("+3 listed in APB_BD_V4") == "+৩ APB_BD_V4-এ তালিকাভুক্ত"


def test_a_species_hidden_on_plant_pages_is_not_a_folk_use_either(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(S, "load_hidden_species", lambda: frozenset({"terminalia chebula"}))
    assert ask(mini_pipeline(tmp_path, FakeLLM()), "constipation").traditional == []

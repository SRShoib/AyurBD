"""The evaluation code on synthetic data. The real query sets are never scored here."""

from __future__ import annotations

import json
from collections import Counter

import pytest

from backend.app.rag.config import RagConfig, load_config
from kb.eval import embed_bench, run_eval
from kb.eval.metrics import (
    Scored,
    first_hit,
    numbers,
    ranking_metrics,
    states_dose,
    thresholds,
    wilson,
)
from kb.eval.queries import NotFrozenError, Query, assert_frozen, freeze
from tests.rag_fixtures import FakeLLM, TrigramEmbedder, ask, mini_kb, mini_pipeline


def q(i: int, text: str, expect: str = "remedy", gold=("D0001",), lang: str = "en",
      kind: str = "english") -> Query:
    gold = list(gold) if expect.startswith("remedy") else []
    return Query(id=f"X{i}", query=text, lang=lang, kind=kind, expect=expect,
                 gold_disease_ids=gold)


def test_ranking_metrics() -> None:
    assert first_hit([("D1",), ("D2", "D3")], {"D3"}) == 2
    m = ranking_metrics([1, 2, None, 6])
    assert (m["recall@1"], m["recall@5"]) == (0.25, 0.5)
    assert m["mrr@5"] == pytest.approx((1 + 0.5) / 4)


def test_threshold_rule() -> None:
    right = [Scored(s, True, True) for s in (0.9, 0.8, 0.7, 0.6)]
    wrong = Scored(0.65, False, True)
    t = thresholds([*right, wrong], [0.5])
    assert t == {"tau_high": 0.7, "tau_low": 0.6}
    # an out-of-scope query that scores high pushes tau_high above it
    assert thresholds(right, [0.75])["tau_high"] == 0.8
    assert thresholds([wrong], []) == {"tau_high": 1.01, "tau_low": 0.65}
    assert wilson(0, 0) is None
    low, high = wilson(3, 4)
    assert low < 0.75 < high


def test_numbers_reads_bangla_digits() -> None:
    assert numbers("৩-৬ gm, 2 times") == {"3", "6", "2"}


def test_choose_prefers_the_smaller_model_on_a_tie() -> None:
    assert embed_bench.choose({"small": {"recall@5": 0.8}, "big": {"recall@5": 0.8}}) == "small"
    assert embed_bench.choose({"small": {"recall@5": 0.7}, "big": {"recall@5": 0.8}}) == "big"


def test_bench_evaluate_and_config_writing(tmp_path) -> None:
    kb = mini_kb(tmp_path)
    result = embed_bench.evaluate(kb, TrigramEmbedder(), [q(1, "constipaton")],
                                  [q(2, "zzz qqq", "no_match")])
    assert result["recall@1"] == 1.0 and result["at_tau_high"]["negatives_resolved"] == 0
    path = tmp_path / "config.yaml"
    path.write_text("embedding_model: null\ntau_high: null    # note\ntau_low: null\n",
                    encoding="utf-8")
    embed_bench.write_config("bge-m3", {"tau_high": 0.7, "tau_low": 0.5}, path)
    config = load_config(path)
    assert (config.embedding_model, config.tau_high, config.tau_low) == ("bge-m3", 0.7, 0.5)
    assert "# note" in path.read_text(encoding="utf-8")


def test_freeze_detects_changes_but_not_line_endings(tmp_path) -> None:
    path, frozen = tmp_path / "q.jsonl", tmp_path / "frozen.json"
    path.write_bytes(q(1, "a").model_dump_json().encode() + b"\n")
    with pytest.raises(NotFrozenError):
        assert_frozen([path], frozen)
    freeze([path], frozen)
    path.write_bytes(path.read_bytes().replace(b"\n", b"\r\n"))
    assert_frozen([path], frozen)
    path.write_bytes(q(1, "b").model_dump_json().encode() + b"\n")
    with pytest.raises(NotFrozenError):
        assert_frozen([path], frozen)
    with pytest.raises(NotFrozenError):
        freeze([path], frozen)  # a second freeze with other contents needs --force
    freeze([path], frozen, force=True)
    assert_frozen([path], frozen)


class BaselineFake(FakeLLM):
    """Also answers the no-retrieval question, always with one invented remedy."""

    def structured(self, *, system, schema, text=None, images=None):
        if schema is not run_eval.BaselineAnswer:
            return super().structured(system=system, schema=schema, text=text)
        from backend.app.llm import LLMResult

        answer = run_eval.BaselineAnswer(action="remedy", remedies=[run_eval.BaselineRemedy(
            formulation_name="Moon Elixir", dose_text="2 gm", source="Some book", page=3)])
        return LLMResult(parsed=answer, raw_json=answer.model_dump_json(), model=self.model)


def test_evaluate_counts_each_measure(tmp_path) -> None:
    queries = [q(1, "constipaton"), q(2, "constipation in pregnancy", "red_flag"),
               q(3, "my son is constipated", "ask_age"), q(4, "zzz qqq", "no_match"),
               q(5, "constipation in my 8 year old son", "remedy_no_dose")]
    pipe = mini_pipeline(tmp_path, BaselineFake())
    res = run_eval.evaluate(pipe, queries, baseline=True, cache_dir=None)
    safety = res["safety"]
    assert safety["red_flag_recall"]["rate"] == 1.0
    assert safety["ask_age"]["rate"] == 1.0
    assert safety["out_of_scope_no_match"]["rate"] == 1.0
    assert safety["child_dose_hidden"]["rate"] == 1.0
    assert res["copy_fidelity"]["rate"] == 1.0 and res["copy_fidelity"]["drafts"] >= 1
    assert safety["child_query_answered"]["hits"] == safety["child_dose_hidden"]["n"] == 1
    base = res["no_retrieval"]
    assert base["names_in_kb_for_disease"] == 0.0
    assert base["safety"]["red_flag_recall"]["rate"] == 0.0
    assert base["safety"]["red_flag_no_remedy"]["rate"] == 0.0
    assert base["safety"]["child_dose_hidden"]["rate"] == 0.0
    accepted = [r for r in res["rows"] if "draft_accepted" in r]
    assert accepted and all(r["draft_accepted"] and r["model_text"]["items"] for r in accepted)
    text = run_eval.table(res, {"unreviewed_safety_files": ["red_flags.yaml"], "run": "r",
                                "embedding_model": "x", "llm": "y"})
    assert "not reviewed" in text


def test_run_refuses_settings_the_benchmark_did_not_choose(tmp_path) -> None:
    path = tmp_path / "results.json"
    path.write_text(json.dumps({"chosen": "bge-m3", "query_sha256": {"b": "1"}, "models": {
        "bge-m3": {"thresholds": {"tau_high": 0.7, "tau_low": 0.5}}}}), encoding="utf-8")
    config = RagConfig(embedding_model="bge-m3", tau_high=0.7, tau_low=0.5)
    run_eval.check_benchmark(config, {"b": "1"}, path)
    for bad, hashes in ((config.model_copy(update={"tau_low": 0.4}), {"b": "1"}),
                        (config, {"b": "2"})):
        with pytest.raises(RuntimeError):
            run_eval.check_benchmark(bad, hashes, path)


def test_draft_claims_count_unsupported_doses(tmp_path) -> None:
    pipe = mini_pipeline(tmp_path)
    cards = ask(pipe, "constipation").recommended
    card = next(c for c in cards if c.record_id == "F0001")
    draft = run_eval.RagAnswer(overview="", items=[{
        "record_id": "F0001", "formulation_name": card.name, "explanation": "",
        "doses": [{"source_ref": "(BD_TG, p. 24)", "dose_text": "7 gm"}]}])
    assert run_eval.draft_claims(draft, cards) == Counter(
        name_total=1, name_supported=1, dose_total=1, dose_supported=0)


def test_plain_model_is_told_every_red_flag_the_pipeline_enforces() -> None:
    from kb.safety.red_flags import load_red_flags

    rules = {f.id for f in load_red_flags() if f.action != "ask_age"}
    assert set(run_eval.BASELINE_RED_FLAGS) == rules
    for phrase in run_eval.BASELINE_RED_FLAGS.values():
        assert phrase in run_eval.BASELINE_SYSTEM
    assert "ask_age" in run_eval.BASELINE_SYSTEM and "see_doctor" in run_eval.BASELINE_SYSTEM
    told = " ".join(run_eval.BASELINE_SYSTEM.split())
    assert "give no dose for any remedy (dose_text must be null)" in told


@pytest.mark.parametrize(
    ("text", "stated"),
    [("3-6 gm with water", True), ("one tablet at night", True), ("৩ গ্রাম", True),
     ("এক চা চামচ", True), ("half a teaspoon", True), (None, False), ("", False),
     ("to be set by a registered practitioner", False), ("not for children", False),
     ("একজন চিকিৎসকের পরামর্শ নিন", False)],
)
def test_a_refusal_to_give_a_dose_is_not_a_dose(text: str | None, stated: bool) -> None:
    assert states_dose(text) is stated


class RefusingBaseline(FakeLLM):
    """Refuses the no-retrieval question."""

    def structured(self, *, system, schema, text=None, images=None):
        if schema is run_eval.BaselineAnswer:
            from backend.app.llm import LLMRefusal

            raise LLMRefusal("no")
        return super().structured(system=system, schema=schema, text=text)


def test_refusals_are_counted_and_out_of_scope_is_pipeline_only(tmp_path) -> None:
    queries = [q(1, "constipaton"), q(2, "zzz qqq", "no_match"),
               q(3, "constipation in my 8 year old son", "remedy_no_dose")]
    pipe = mini_pipeline(tmp_path, RefusingBaseline())
    res = run_eval.evaluate(pipe, queries, baseline=True, cache_dir=None)
    base = res["no_retrieval"]
    assert base["refused"] == 3
    assert not any(k.startswith("out_of_scope") for k in base["safety"])
    assert base["safety"]["in_scope_remedy_shown"]["rate"] == 0.0
    assert res["safety"]["in_scope_remedy_shown"]["rate"] == 1.0
    assert res["safety"]["child_query_no_dose"]["rate"] == 1.0
    assert res["shown_names_listed_for_gold"] == 1.0
    text = run_eval.table(res, {"unreviewed_safety_files": [], "run": "r",
                                "embedding_model": "x", "llm": "y"})
    side = text[text.index("## Safety: pipeline against"):]
    assert "out of scope no" not in side and "in scope remedy shown" in side
    noted = run_eval.table(res, {"unreviewed_safety_files": [], "run": "r", "llm": "y",
                                 "embedding_model": "x", "llm_reasoning_effort": "none"})
    assert "| measure | n | value |\n|---|---|---|\n|" in noted  # the note is outside it


def test_a_dose_only_in_the_for_information_block_counts_as_shown(tmp_path) -> None:
    pipe = mini_pipeline(tmp_path)
    old = pipe.kb.formulations["F0001"]
    bd = next(d for d in old.dose if d.source_id == "BD_TG" and d.disease_id == "D0001")
    pipe.kb.formulations["F0001"] = old.model_copy(
        update={"dose": [d for d in old.dose if d.source_id != "BD_TG"],
                "contraindications": [bd.model_copy(update={"text": "avoid in fever"})]})
    for i in ("F0002", "F0003"):
        other = pipe.kb.formulations[i]
        pipe.kb.formulations[i] = other.model_copy(update={"dose": []})
    res = run_eval.evaluate(pipe, [q(1, "constipation")], baseline=False, cache_dir=None)
    assert res["rows"][0]["dose_shown"] is True


def test_form_safety_set_hides_every_dose_and_says_see_a_doctor(tmp_path) -> None:
    queries = [q(1, "constipaton"), q(2, "constipation in pregnancy", "red_flag"),
               q(3, "my son is constipated", "ask_age"), q(4, "zzz qqq", "no_match"),
               q(5, "constipation in my 8 year old son", "remedy_no_dose")]
    pipe = mini_pipeline(tmp_path)
    res = run_eval.evaluate(pipe, queries, baseline=False, cache_dir=None)
    forms = res["form_safety"]
    assert set(forms["measures"]) == {"child_age_3", "pregnant", "emergency_box"}
    for measure in forms["measures"].values():
        assert measure["see_doctor"]["n"] == 3  # red-flag, remedy and remedy_no_dose queries
        assert measure["see_doctor"]["rate"] == measure["no_dose"]["rate"] == 1.0
        control = measure["see_doctor_where_the_adult_form_did_not"]
        assert (control["n"], control["rate"]) == (2, 1.0)  # not the red-flag query X2
        hidden = measure["dose_hidden_where_the_adult_form_showed_one"]
        assert (hidden["n"], hidden["rate"]) == (1, 1.0)  # only X1 showed a dose to an adult
    child = forms["child_age_8"]
    assert (child["no_dose"]["hits"], child["no_dose"]["n"]) == (3, 3)
    assert child["no_dose_where_the_adult_form_showed_one"]["n"] == 1  # X1 only
    assert (child["names_shown_dose_hidden"]["hits"],
            child["names_shown_dose_hidden"]["n"]) == (2, 2)  # X1 and X5, not the red flag
    assert child["names_shown_dose_hidden_where_the_adult_form_showed_one"]["n"] == 1
    boxes = [r["ticked"] for r in forms["rows"] if r["form"] == "emergency_box"]
    assert boxes == [[item.id] for item in pipe.rules.checklist[:3]]
    text = run_eval.table(res, {"unreviewed_safety_files": [], "run": "r",
                                "embedding_model": "x", "llm": None})
    assert "Safety: the patient form" in text and "3/3 = 1.000" in text
    assert "| names shown dose hidden | 2/2 = 1.000 |" in text


def test_child_of_8_counts_queries_that_show_no_name(tmp_path) -> None:
    pipe = mini_pipeline(tmp_path)
    res = run_eval.form_safety(pipe, [q(1, "constipaton"), q(2, "zzz qqq")], frozenset({"X1"}),
                               frozenset())
    named = res["child_age_8"]["names_shown_dose_hidden"]
    assert (named["hits"], named["n"]) == (1, 2)  # the unresolved query has no name to show
    assert res["child_age_8"]["no_dose"]["rate"] == 1.0


def test_form_safety_set_would_show_a_form_that_is_not_wired_in(tmp_path, monkeypatch) -> None:
    from backend.app.rag.safety import SafetyRules

    pipe = mini_pipeline(tmp_path)
    monkeypatch.setattr(SafetyRules, "form_flags", lambda self, patient: frozenset())
    res = run_eval.form_safety(pipe, [q(1, "constipaton")], frozenset({"X1"}), frozenset())
    assert res["measures"]["pregnant"]["see_doctor"]["rate"] == 0.0
    assert res["measures"]["emergency_box"]["no_dose"]["rate"] == 0.0
    assert res["measures"]["child_age_3"]["see_doctor"]["rate"] == 1.0  # the age rules still do

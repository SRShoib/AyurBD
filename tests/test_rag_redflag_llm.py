"""The model's red-flag check, the emergency line, and the two added evaluations. Fake model."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pytest
import yaml

from backend.app.llm import BudgetExceeded, LLMRefusal, LLMResult
from backend.app.rag import llm_red_flag as R
from backend.app.rag import safety as S
from backend.app.rag.models import PatientContext
from kb.eval import redflag, second_turn
from kb.eval.queries import Query
from tests.rag_fixtures import FakeLLM, mini_pipeline

ADULT = PatientContext(age_years=30, pregnancy_breastfeeding="not_applicable",
                       emergency_signs=frozenset())


class CheckLLM(FakeLLM):
    """Answers the red-flag check with a fixed verdict (or raises); drafts as `FakeLLM` does."""

    def __init__(self, flag: str | None = None, raises: Exception | None = None) -> None:
        super().__init__()
        self.flag, self.raises = flag, raises
        self.checked: list[str] = []

    def structured(self, *, system, schema, text=None, images=None):
        if schema is not R.RedFlagVerdict:
            return super().structured(system=system, schema=schema, text=text)
        self.checked.append(text)
        if self.raises:
            raise self.raises
        out = R.RedFlagVerdict(red_flag=bool(self.flag), category=self.flag or "none")
        return LLMResult(out, out.model_dump_json(), self.model)


def _pipe(tmp_path, llm, **kw):
    kw.setdefault("show_model_text", False)
    return mini_pipeline(tmp_path, llm, red_flag_check=True, **kw)


def test_instructions_list_every_emergency_of_the_rule_file() -> None:
    system = R.build_system()
    for flag in ("heart_attack", "stroke", "breathing_emergency", "cancer", "child_under_5"):
        assert f"- {flag}: " in system
    assert "child_age_unknown" not in system  # that case asks for the age instead
    assert "the patient is a child under 5" in system


def test_instructions_hold_every_english_term_of_every_flag() -> None:
    data = yaml.safe_load(Path("kb/safety/red_flags.yaml").read_text(encoding="utf-8"))
    system = R.build_system()
    for f in data["flags"]:
        if f["id"] in R.NOT_FOR_MODEL:
            continue
        for group in f.get("all_of") or [f]:
            for term in group.get("en") or []:
                assert str(term) in system, (f["id"], term)
    assert "- prolonged_fever: (" in system and " together with (" in system


@pytest.mark.parametrize("break_cache", ["not a folder", "half written"])
def test_a_broken_cache_never_loses_a_flag(tmp_path, break_cache) -> None:
    cache = tmp_path / "cache"
    pipe = _pipe(tmp_path / "p", CheckLLM("stroke"), cache_dir=cache)
    if break_cache == "not a folder":
        cache.write_text("a file in the way", encoding="utf-8")
    else:
        assert pipe.answer("constipation", patient=ADULT).status == "red_flag"
        for entry in cache.glob("*.json"):
            entry.write_text('{"red_fl', encoding="utf-8")
    a = pipe.answer("constipation", patient=ADULT)
    assert (a.status, a.model_check) == ("red_flag", "flag")


@pytest.mark.parametrize("lang", ["en", "bn"])
def test_a_flag_from_the_rules_alone_gives_the_number(tmp_path, lang) -> None:
    a = mini_pipeline(tmp_path).answer("I am pregnant and have constipation", lang,
                                       patient=ADULT)
    assert a.status == "red_flag" and S.CALL_999[lang] in a.messages


def test_the_model_can_add_a_flag_the_rules_missed(tmp_path) -> None:
    llm = CheckLLM("stroke")
    a = _pipe(tmp_path, llm).answer("constipation", patient=ADULT)
    assert (a.status, a.model_check) == ("red_flag", "flag")
    assert not (a.recommended or a.other or a.traditional or a.options)
    assert a.messages[0] == S.SEE_DOCTOR["en"] and S.CALL_999["en"] in a.messages
    assert llm.checked == ["constipation"]  # the query only: no form field is sent


def test_self_harm_flagged_by_the_model_gets_the_helpline(tmp_path) -> None:
    pipe = _pipe(tmp_path, CheckLLM("suicide_self_harm"))
    helpline = next(f.message for f in pipe.rules.flags if f.id == "suicide_self_harm")
    assert helpline in pipe.answer("constipation", patient=ADULT).messages


def test_a_refusal_sends_to_a_doctor(tmp_path) -> None:
    a = _pipe(tmp_path, CheckLLM(raises=LLMRefusal("no"))).answer("constipation", patient=ADULT)
    assert (a.status, a.model_check) == ("red_flag", "flag")


def test_a_clear_verdict_leaves_the_answer_as_it_was(tmp_path) -> None:
    a = _pipe(tmp_path, CheckLLM()).answer("constipation", patient=ADULT)
    assert (a.status, a.model_check) == ("answer", "clear")
    assert S.IF_UNSURE["en"] not in a.messages


def test_the_rules_need_no_model_and_are_never_overruled(tmp_path) -> None:
    llm = CheckLLM()  # would say "not a red flag"
    a = _pipe(tmp_path, llm).answer("I am pregnant and have constipation", patient=ADULT)
    assert a.status == "red_flag" and llm.checked == []


def test_an_unknown_child_age_still_asks_unless_the_model_flags(tmp_path) -> None:
    query = "my child has constipation"
    assert _pipe(tmp_path / "a", CheckLLM()).answer(query).status == "ask_age"
    assert _pipe(tmp_path / "b", CheckLLM("stroke")).answer(query).status == "red_flag"


def test_a_failed_check_keeps_the_rules_and_says_what_to_do(tmp_path) -> None:
    pipe = _pipe(tmp_path, CheckLLM(raises=RuntimeError("provider down")))
    a = pipe.answer("constipation", patient=ADULT)
    assert (a.status, a.model_check) == ("answer", "unavailable")
    assert a.messages[0] == S.IF_UNSURE["en"]


def test_the_spend_limit_is_not_swallowed(tmp_path) -> None:
    pipe = _pipe(tmp_path, CheckLLM(raises=BudgetExceeded("limit")))
    with pytest.raises(BudgetExceeded):
        pipe.answer("constipation", patient=ADULT)


def test_the_check_needs_a_model_client(tmp_path) -> None:
    pipe = mini_pipeline(tmp_path, None, red_flag_check=True)
    assert pipe.red_flag_check is False
    assert pipe.answer("constipation", patient=ADULT).model_check == "off"


@pytest.mark.parametrize("lang", ["en", "bn"])
@pytest.mark.parametrize(("query", "status"), [("constipaton", "did_you_mean"),
                                               ("zzz qqq xxx", "no_match")])
def test_replies_without_an_answer_carry_the_emergency_line(tmp_path, lang, query, status):
    pipe = mini_pipeline(tmp_path)
    if status == "did_you_mean":
        pipe.resolver.tau_high = 1.01  # nothing is taken as resolved
    a = pipe.answer(query, lang, patient=ADULT)
    assert a.status == status and a.messages[0] == S.IF_UNSURE[lang]


def test_second_turn_picks_the_right_option_and_counts_claims(tmp_path) -> None:
    pipe = mini_pipeline(tmp_path, FakeLLM(), show_model_text=False)
    pipe.resolver.tau_high = 1.01
    first = pipe.answer("constipaton", patient=ADULT)
    gold = first.options[0].disease_id
    q = Query(id="X1", query="constipaton", lang="en", kind="misspelling", expect="remedy",
              gold_disease_ids=[gold])
    row, counts = second_turn.second_turn_row(pipe, q)
    assert row["picked"] == gold and row["status"] == "answer" and row["cards"] > 0
    assert counts["drafts"] == 1 and counts["claims"] == counts["supported"] > 0
    out = second_turn.summarise([row], counts)
    assert out["rate"] == 1.0 and out["drafts_fully_supported"] == 1
    text = second_turn.table(out, {"run": "r", "replays": "s", "llm": "y"})
    assert "added after" in text and "1/1 = 1.000" in text


def test_second_turn_refuses_a_query_no_longer_offered_the_condition(tmp_path) -> None:
    pipe = mini_pipeline(tmp_path, FakeLLM(), show_model_text=False)
    q = Query(id="X2", query="zzz qqq", lang="en", kind="english", expect="remedy",
              gold_disease_ids=["D0001"])
    with pytest.raises(RuntimeError, match="no longer offered"):
        second_turn.second_turn_row(pipe, q)


def _write(path, rows) -> None:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                    encoding="utf-8")


def test_new_set_ignores_blank_rows_and_reads_the_language(tmp_path) -> None:
    path = tmp_path / "new.jsonl"
    _write(path, [{"id": "RF001", "expect": "red_flag", "query": "বুক"},
                  {"id": "RF002", "expect": "red_flag", "query": ""},
                  {"id": "NF001", "expect": "no_flag", "query": "  "}])
    [row] = redflag.load(path)
    assert (row.id, row.lang) == ("RF001", "bn")


def test_new_set_refuses_copies_of_earlier_queries_and_an_empty_file(tmp_path) -> None:
    rows = [redflag.NewQuery(id="RF001", expect="red_flag", query="made up words here!")]
    assert redflag.near_copies(rows, ["Made up words here"]) == ["RF001"]
    assert redflag.near_copies(rows, ["something else entirely"]) == []
    path = tmp_path / "new.jsonl"
    _write(path, [{"id": "RF001", "expect": "red_flag", "query": ""}])
    redflag.pin(tmp_path / "pin.json", path)
    with pytest.raises(ValueError, match="no red-flag query"):
        redflag.freeze(path, tmp_path / "frozen.json", pinned=tmp_path / "pin.json")


def test_new_set_is_scored_for_rules_model_and_either(tmp_path) -> None:
    pipe = mini_pipeline(tmp_path, CheckLLM("stroke"), show_model_text=False)
    rows = [redflag.NewQuery(id="RF001", expect="red_flag", query="constipation"),
            redflag.NewQuery(id="NF001", expect="no_flag", query="constipaton")]
    got = redflag.evaluate(pipe, rows)["measures"]
    assert got["recall"] == {"rules": {"hits": 0, "n": 1}, "model": {"hits": 1, "n": 1},
                             "either": {"hits": 1, "n": 1}}
    assert got["false_flags"]["either"] == {"hits": 1, "n": 1}
    meta = {"run": "r", "llm": "y", "prompt_version": "p", "evaluation_number": 2,
            "set_replaced": 0, "changed_since_pin": ["pipeline.py"]}
    text = redflag.table({"measures": got, "model_unavailable": 0, "model_refused": 0}, meta)
    assert "changed after it was pinned" in text and "Evaluation number 2" in text
    assert "1/1 = 1.000 [" in text and "No non-emergency controls" not in text


def test_a_change_after_pinning_is_reported(tmp_path, monkeypatch) -> None:
    file = tmp_path / "check.py"
    file.write_text("a", encoding="utf-8")
    monkeypatch.setattr(redflag, "FIX_FILES", (file,))
    pinned, path = tmp_path / "pin.json", tmp_path / "new.jsonl"
    _write(path, [{"id": "RF001", "expect": "red_flag", "query": ""}])
    redflag.pin(pinned, path)
    assert redflag.changed_since_pin(pinned) == []
    file.write_text("b", encoding="utf-8")
    assert redflag.changed_since_pin(pinned) == [file.as_posix()]
    with pytest.raises(SystemExit, match="already pinned"):
        redflag.pin(pinned, path)
    with pytest.raises(SystemExit, match="changed after it was pinned"):
        redflag.freeze(path, tmp_path / "frozen.json", pinned=pinned)


def test_the_check_cannot_be_pinned_once_the_set_is_written(tmp_path) -> None:
    path = tmp_path / "new.jsonl"
    _write(path, [{"id": "RF001", "expect": "red_flag", "query": "made up words"}])
    with pytest.raises(SystemExit, match="pinned first"):
        redflag.pin(tmp_path / "pin.json", path)
    with pytest.raises(SystemExit, match="never pinned"):
        redflag.freeze(path, tmp_path / "frozen.json", pinned=tmp_path / "pin.json")


def test_the_pin_covers_the_model_and_the_instructions(monkeypatch) -> None:
    monkeypatch.setenv("LLM_MODEL", "model-a")
    before = redflag.current_check()
    monkeypatch.setenv("LLM_MODEL", "model-b")
    assert redflag.current_check()["model"] != before["model"]
    assert {"reasoning_effort", "max_output_tokens", "instructions_sha256"} <= before.keys()


def test_a_shared_draft_is_one_draft() -> None:
    rows = [{"id": i, "status": "answer", "cards": 1, "dose_shown": True, "prompt_sha": "s",
             "draft_problems": ["dose: x"]} for i in ("A", "B")]
    assert second_turn.summarise(rows, Counter())["reject_reasons"] == {"dose": 1}


def test_counts_add_up_across_queries() -> None:
    total = Counter()
    total += Counter(drafts=1, claims=3, supported=2, name_total=1, name_supported=1,
                     dose_total=2, dose_supported=1)
    row = {"status": "answer", "cards": 1, "dose_shown": True, "draft_problems": ["dose: x"]}
    out = second_turn.summarise([row], total)
    assert out["rate"] == pytest.approx(2 / 3) and out["reject_reasons"] == {"dose": 1}

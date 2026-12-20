"""The spend limit and the usage it is counted from."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from pydantic import BaseModel

from backend.app.llm import BudgetExceeded, LLMRefusal, LLMResult, OpenAIClient
from backend.app.rag.prompt import cached_structured
from kb.eval import budget, run_eval
from kb.eval.queries import Query
from tests.rag_fixtures import FakeLLM, ask, mini_pipeline

PRICES = {"input": 0.10, "cached_input": 0.01, "cache_write": 0.125, "output": 0.50}


class Out(BaseModel):
    word: str


class Priced:
    """A client that reports a fixed usage; `fail` raises instead."""

    model = "gpt-6-luna"
    max_output_tokens = 1000
    reasoning_effort = "none"

    def __init__(self, fail: Exception | None = None) -> None:
        self.fail, self.calls = fail, 0

    def structured(self, *, system, schema, text=None, images=None):
        self.calls += 1
        if self.fail:
            raise self.fail
        return LLMResult(parsed=Out(word="x"), raw_json='{"word":"x"}', model=self.model,
                         input_tokens=1000, cached_tokens=400, output_tokens=200,
                         reasoning_tokens=50)


def metered(tmp_path, inner, limit: float = 1.0) -> budget.Metered:
    return budget.Metered(inner, limit_usd=limit, ledger=tmp_path / "spend.jsonl", prices=PRICES)


def test_cost_counts_cached_written_and_reasoning_tokens_once() -> None:
    usage = {"input_tokens": 1_000_000, "cached_tokens": 200_000, "cache_write_tokens": 100_000,
             "output_tokens": 1_000_000, "reasoning_tokens": 400_000}
    # 0.7M plain input, 0.2M cached, 0.1M written, 1M output (the reasoning is inside it)
    assert budget.cost_usd(usage, PRICES) == pytest.approx(0.07 + 0.002 + 0.0125 + 0.5)


def test_prices_cover_the_model_and_its_dated_names_only() -> None:
    assert budget.load_prices("gpt-6-luna") == budget.load_prices("gpt-6-luna-2026-09-01")
    assert budget.load_prices("gpt-6-luna")["output"] == 0.50
    for other in ("gpt-6-lunatic", "gpt-6-sol"):
        with pytest.raises(ValueError, match="no price"):
            budget.load_prices(other)


def test_stops_before_the_call_that_could_cross_the_limit_and_remembers(tmp_path) -> None:
    inner = Priced()
    first = metered(tmp_path, inner, limit=0.002)
    bound = first.bound_usd("s", "t")
    made = 0
    with pytest.raises(BudgetExceeded):
        for _ in range(100):
            first.structured(system="s", schema=Out, text="t")
            made += 1
    assert made == inner.calls > 0 and first.spent <= 0.002 < first.spent + bound
    again = metered(tmp_path, inner, limit=0.002)  # a restart reads the ledger
    assert again.spent == pytest.approx(first.spent)
    with pytest.raises(BudgetExceeded):
        again.structured(system="s", schema=Out, text="t")
    assert inner.calls == made
    total = budget.totals(budget.read_ledger(tmp_path / "spend.jsonl"))
    assert (total["calls"], total["reasoning_tokens"]) == (made, 50 * made)


def test_failed_calls_are_charged(tmp_path) -> None:
    usage = {"input_tokens": 1_000_000, "output_tokens": 0}
    refused = metered(tmp_path / "a", Priced(LLMRefusal("no", usage)))
    with pytest.raises(LLMRefusal):
        refused.structured(system="s", schema=Out, text="t")
    assert refused.spent == pytest.approx(0.10)
    broken = metered(tmp_path / "b", Priced(RuntimeError("down")))
    with pytest.raises(RuntimeError):
        broken.structured(system="s", schema=Out, text="t")
    assert broken.spent == pytest.approx(broken.bound_usd("s", "t"))  # it may have been billed


def test_a_limit_needs_an_output_bound(tmp_path) -> None:
    inner = Priced()
    inner.max_output_tokens = None
    with pytest.raises(ValueError, match="max_output_tokens"):
        metered(tmp_path, inner)


def test_the_client_sends_the_settings_and_reads_the_usage() -> None:
    sent: dict = {}

    def parse(**kwargs):
        sent.update(kwargs)
        usage = SimpleNamespace(
            input_tokens=10, output_tokens=7,
            input_tokens_details=SimpleNamespace(cached_tokens=4),
            output_tokens_details=SimpleNamespace(reasoning_tokens=3))
        return SimpleNamespace(output_parsed=Out(word="x"), usage=usage, model="m-2",
                               service_tier="default")

    inner = SimpleNamespace(responses=SimpleNamespace(parse=parse))
    client = OpenAIClient("m", client=inner, reasoning_effort="none", service_tier="default",
                          max_output_tokens=8000)
    r = client.structured(system="S", schema=Out, text="T")
    assert sent["reasoning"] == {"effort": "none"} and sent["max_output_tokens"] == 8000
    assert sent["service_tier"] == "default"
    assert (r.cached_tokens, r.reasoning_tokens, r.cache_write_tokens) == (4, 3, 0)
    assert (r.served_model, r.service_tier) == ("m-2", "default")


def test_the_reasoning_setting_is_part_of_the_cache_key(tmp_path) -> None:
    inner = Priced()
    for effort in ("none", "low", "low"):
        inner.reasoning_effort = effort
        cached_structured(inner, system="s", text="t", schema=Out, version="v",
                          cache_dir=tmp_path)
    assert inner.calls == 2


def test_the_limit_stops_the_evaluation_and_keeps_the_finished_queries(tmp_path) -> None:
    llm = FakeLLM()
    llm.max_output_tokens = 1000
    pipe = mini_pipeline(tmp_path, llm)
    pipe.llm = budget.Metered(llm, limit_usd=0.0, ledger=tmp_path / "s.jsonl", prices=PRICES)
    with pytest.raises(BudgetExceeded):  # not swallowed as a failed draft
        pipe.draft(ask(pipe, "constipation"))
    queries = [Query(id="X1", query="I have chest pain", lang="en", kind="red_flag",
                     expect="red_flag", gold_disease_ids=[]),
               Query(id="X2", query="constipation", lang="en", kind="english", expect="remedy",
                     gold_disease_ids=["D0001"])]
    rows: list[dict] = []
    with pytest.raises(BudgetExceeded):
        run_eval.evaluate(pipe, queries, baseline=False, cache_dir=None, rows=rows)
    assert [r["id"] for r in rows] == ["X1"] and not llm.calls
    run_eval.save_stopped(tmp_path / "run", "limit", rows, len(queries))
    assert (tmp_path / "run" / "stopped.json").exists()
    assert not (tmp_path / "run" / "results.json").exists()


@pytest.mark.parametrize(
    ("raw", "value"),
    [("openai         # anthropic | openai | ollama", "openai"), ("gpt-6-luna", "gpt-6-luna"),
     ('"a # b"  # note', "a # b"), ("abc#def", "abc#def"), ("  # only a comment", ""),
     ("'q'", "q")],
)
def test_dotenv_values_drop_a_trailing_comment(raw: str, value: str) -> None:
    from backend.app.llm import _env_value

    assert _env_value(raw) == value


def test_refusals_are_cached_and_an_interrupted_call_is_charged(tmp_path) -> None:
    refusing = Priced(LLMRefusal("no"))
    for _ in range(2):
        with pytest.raises(LLMRefusal):
            cached_structured(refusing, system="s", text="t", schema=Out, version="v",
                              cache_dir=tmp_path / "cache")
    assert refusing.calls == 1
    stopped = metered(tmp_path, Priced(KeyboardInterrupt()))
    with pytest.raises(KeyboardInterrupt):
        stopped.structured(system="s", schema=Out, text="t")
    assert stopped.spent == pytest.approx(stopped.bound_usd("s", "t"))


def test_pilot_refuses_copies_and_frozen_conditions_and_estimates_safely(tmp_path) -> None:
    from kb.eval import pilot
    from kb.eval.queries import TEST_PATH, load_queries

    assert len(pilot.practice_queries()) == 8
    seen = next(q for q in load_queries(TEST_PATH) if q.gold_disease_ids)
    bad = tmp_path / "p.jsonl"
    for row in ({"id": "A", "query": seen.query + " please", "about": None},
                {"id": "B", "query": "zzz qqq xxx", "about": seen.gold_disease_ids[0]}):
        bad.write_text(json.dumps(row), encoding="utf-8")
        with pytest.raises(ValueError, match="too close"):
            pilot.practice_queries(bad)

    def row(tag: str) -> dict:
        return {"tag": tag, "outcome": "ok", "input_tokens": 1000, "output_tokens": 100,
                "cost_usd": 0.001}

    rows = [{"id": "P1", "cards": 2, "draft": {}, "prompt_bytes": 2000}]
    ledger = [row("draft P1"), row("baseline P1")]
    args = {"queries": 10, "in_scope": 5}
    assert pilot.estimate(rows, ledger, [(2000, 2)], PRICES, **args) is None  # no draft text
    rows[0]["draft"] = {"overview": "x"}
    got = pilot.estimate(rows, ledger, [(2000, 2)], PRICES, **args)
    assert got["drafts_measured"] == 1 and got["tokens_per_prompt_byte"] == 0.5
    assert got["full_run_usd_expected"] == pytest.approx(10 * 0.001 + 5 * 0.00015)
    assert pilot.estimate(rows, [row("baseline P1")], [(2000, 2)], PRICES, **args) is None
    written = [row("draft P1") | {"cache_write_tokens": 1000}, row("baseline P1")]
    dearer = pilot.estimate(rows, written, [(2000, 2)], PRICES, **args)
    assert dearer["cache_write_share_of_draft_input"] == 1
    assert dearer["full_run_usd_expected"] - got["full_run_usd_expected"] == pytest.approx(
        5 * 1000 * (PRICES["cache_write"] - PRICES["input"]) / 1_000_000)

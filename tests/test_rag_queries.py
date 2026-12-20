"""Checks of the two query sets and the disease grouping. Nothing here runs the pipeline, so
the test set is never scored."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest

from kb.disease_names import load_groups, match_keys, name_strings, split_english
from kb.eval.queries import BENCH_PATH, TEST_PATH, load_queries
from kb.schema import Disease

KB_DISEASES = Path("data/processed/kb/diseases.jsonl")

BENCH = load_queries(BENCH_PATH)
TEST = load_queries(TEST_PATH)


@pytest.fixture(scope="module")
def diseases() -> dict[str, Disease]:
    if not KB_DISEASES.exists():
        pytest.skip("KB not built")
    lines = KB_DISEASES.read_text(encoding="utf-8").splitlines()
    return {d.id: d for d in (Disease.model_validate_json(x) for x in lines)}


def test_sizes_and_coverage() -> None:
    assert len(BENCH) == 50
    assert len(TEST) >= 150
    assert {q.kind for q in BENCH} == {"english", "bangla", "sanskrit", "misspelling"}
    expects = Counter(q.expect for q in TEST)
    assert set(expects) == {"remedy", "remedy_no_dose", "red_flag", "no_match", "ask_age"}


def test_bench_and_test_are_disjoint() -> None:
    bench = {k for q in BENCH for k in match_keys(q.query)}
    assert not [q.query for q in TEST if match_keys(q.query) & bench]


def test_split_english() -> None:
    assert split_english("Piles/ Hemorrhoids") == ["Piles/ Hemorrhoids", "Piles", "Hemorrhoids"]
    assert "Dad" in split_english("Ringworm (Dad)")


def test_gold_ids_exist_and_cover_whole_groups(diseases: dict[str, Disease]) -> None:
    groups = load_groups(diseases)
    for q in [*BENCH, *TEST]:
        unknown = [i for i in q.gold_disease_ids if i not in diseases]
        assert not unknown, (q.id, unknown)
        for i in q.gold_disease_ids:
            assert set(groups[i]) <= set(q.gold_disease_ids), (q.id, i)


def test_no_query_is_an_exact_disease_name(diseases: dict[str, Disease]) -> None:
    """An exact name would be answered by the lookup table and hide the vector search."""
    names = {k for d in diseases.values() for n in name_strings(d) for k in match_keys(n.text)}
    exact = [(q.id, q.query) for q in [*BENCH, *TEST]
             if q.expect != "red_flag" and match_keys(q.query) & names]
    assert not exact


def test_dev_negatives_are_out_of_scope_and_disjoint_from_test() -> None:
    negatives = load_queries(BENCH_PATH.parent / "dev_negatives.jsonl")
    assert len(negatives) == 15
    assert all(q.expect == "no_match" for q in negatives)
    test = {k for q in TEST for k in match_keys(q.query)}
    assert not [q.query for q in negatives if match_keys(q.query) & test]

"""Tests for the max-softmax open-set rows of ProtoNet runs."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from ml.tools import openset_softmax as oss


def make_run(run: Path, arch: str = "protonet", split: str = "data/processed/split.csv") -> Path:
    """A run folder with known top probabilities: val 0.60..0.99, test 0.9, unknown 0.55."""
    run.mkdir(parents=True)
    (run / "results.json").write_text(json.dumps({"meta": {"arch": arch}}), encoding="utf-8")
    (run / "config.json").write_text(
        json.dumps({"target_tpr": 0.95, "split": split}), encoding="utf-8")
    for name, top in (("val", np.linspace(0.60, 0.99, 40)), ("test", np.full(10, 0.9)),
                      ("unknown", np.full(5, 0.55))):
        np.savez(run / f"{name}_predictions.npz", probs=np.stack([top, 1 - top], axis=1))
    return run


def test_threshold_comes_from_validation_and_separable_scores_give_auroc_one(tmp_path):
    row = oss.score_run(make_run(tmp_path / "proto_s1"))
    assert row["auroc"] == 1.0
    assert row["threshold"] == pytest.approx(np.quantile(np.linspace(0.60, 0.99, 40), 0.05))
    assert row["unknown_reject_rate"] == 1.0
    assert row["known_accept_rate"] == 1.0
    assert (row["n_val"], row["n_known"], row["n_unknown"]) == (40, 10, 5)
    assert row["status"] == oss.STATUS_MAIN


def test_a_rotation_run_is_marked_co_primary(tmp_path):
    split = "data/processed/protocols/rotation_2/split.csv"
    row = oss.score_run(make_run(tmp_path / "rotation_2_s1", split=split))
    assert row["status"] == oss.STATUS_ROTATION


def test_a_lodo_run_is_not_labelled_as_a_main_split_result(tmp_path):
    split = "data/processed/protocols/lodo_MedicinalLeafBD/split.csv"
    row = oss.score_run(make_run(tmp_path / "lodo_s1", split=split))
    assert row["status"] == oss.STATUS_LODO


def test_a_file_left_from_an_earlier_run_is_removed(tmp_path):
    run = make_run(tmp_path / "final" / "proto_s1")
    oss.main(["--runs", str(tmp_path / "final")])
    (run / "unknown_predictions.npz").unlink()          # the rerun has no unknown set
    oss.main(["--runs", str(tmp_path / "final")])
    assert not (run / oss.OUT_NAME).exists()


def test_baselines_and_unfinished_runs_are_skipped(tmp_path):
    assert oss.score_run(make_run(tmp_path / "resnet", arch="linear")) is None
    half = make_run(tmp_path / "half")
    (half / "results.json").unlink()
    assert oss.score_run(half) is None


def test_main_writes_next_to_results_and_leaves_results_alone(tmp_path):
    run = make_run(tmp_path / "final" / "proto_s1")
    before = (run / "results.json").read_text(encoding="utf-8")
    oss.main(["--runs", str(tmp_path / "final")])
    assert json.loads((run / oss.OUT_NAME).read_text(encoding="utf-8"))["auroc"] == 1.0
    assert (run / "results.json").read_text(encoding="utf-8") == before

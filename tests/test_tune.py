"""The random search: fixed trials, validation only, resumable."""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import pytest
import yaml

from ml.tools.tune import run_search, sample_trials


def spec(tmp_path, **kw) -> dict:
    base = yaml.safe_load(Path("ml/configs/search_space.yaml").read_text(encoding="utf-8"))
    return {**base, "n_trials": 4, "out_root": (tmp_path / "tune").as_posix(), **kw}


def fake_train(calls: list):
    """Stands in for `train`: writes what a finished run writes; trial 2 scores best."""
    def run(cfg, evaluate_test, make_figures, overwrite):
        calls.append((cfg, evaluate_test))
        i = int(Path(cfg.out_dir).name[1:])
        result = {"meta": {"best_epoch": 3, "epochs_run": 20, "optimizer_steps": 100,
                           "mean_seconds_per_epoch": 1.0},
                  "val": {"f1_macro": [0.1, 0.2, 0.9, 0.3][i], "accuracy": 0.5}}
        out = Path(cfg.out_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "config.json").write_text(json.dumps(asdict(cfg)), encoding="utf-8")
        (out / "results.json").write_text(json.dumps(result), encoding="utf-8")
        return result

    return run


def test_trials_are_fixed_in_advance_and_inside_the_ranges(tmp_path) -> None:
    s = spec(tmp_path, n_trials=200)
    trials = sample_trials(s)
    assert trials == sample_trials(s) and trials[:4] == sample_trials(spec(tmp_path))
    assert trials[0]["lr_backbone"] == 1e-4 and trials[0]["batch_size"] == 32      # defaults
    for t in trials[1:]:
        assert 3e-5 <= t["lr_backbone"] <= 3e-4
        assert t["lr_head"] == pytest.approx(10 * t["lr_backbone"])
        assert 0.01 <= t["weight_decay"] <= 0.1 and 0.1 <= t["lambda_domain"] <= 0.5
        assert 1e-4 <= t["lambda_offset"] <= 1e-2 and t["embed_dim"] in (256, 512, 768)
    assert {t["batch_size"] for t in trials} == {16, 32, 48}


def test_search_never_evaluates_test_resumes_and_picks_the_best_val(tmp_path) -> None:
    calls: list = []
    best = tmp_path / "best.yaml"
    table = run_search(spec(tmp_path), fake_train(calls), best)
    assert len(table) == 4 and len(calls) == 4
    assert all(evaluate_test is False and cfg.variant == "raw" and cfg.epochs == 20
               and cfg.best_from_epoch == 1 for cfg, evaluate_test in calls)
    chosen = yaml.safe_load(best.read_text(encoding="utf-8"))
    assert chosen["lr_head"] == sample_trials(spec(tmp_path))[2]["lr_head"]
    run_search(spec(tmp_path), fake_train(calls), best)
    assert len(calls) == 4                                           # nothing is run twice
    with pytest.raises(ValueError, match="other settings"):
        run_search(spec(tmp_path, epochs=5), fake_train(calls), best)


def test_near_ties_are_decided_by_the_strict_clean_score(tmp_path) -> None:
    def run(cfg, evaluate_test, make_figures, overwrite):
        i = int(Path(cfg.out_dir).name[1:])
        result = {"meta": {"best_epoch": 1, "epochs_run": 1, "optimizer_steps": 1,
                           "mean_seconds_per_epoch": 1.0},
                  "val": {"f1_macro": [0.999, 0.996, 0.998, 0.90][i], "accuracy": 0.5},
                  "val_strict": {"f1_macro": [0.7, 0.9, 0.8, 1.0][i]}}
        return result

    best = tmp_path / "best.yaml"
    run_search(spec(tmp_path), run, best)
    text = best.read_text(encoding="utf-8")
    assert text.startswith("# Trial 1 of 4, chosen by strict-clean")
    assert yaml.safe_load(text)["embed_dim"] == sample_trials(spec(tmp_path))[1]["embed_dim"]


def test_search_refuses_to_resume_after_an_input_changed(tmp_path) -> None:
    calls: list = []
    protos = tmp_path / "protos.pt"
    protos.write_bytes(b"one")
    args = (spec(tmp_path), fake_train(calls), tmp_path / "best.yaml")
    run_search(*args, prototypes=str(protos))
    protos.write_bytes(b"two")
    with pytest.raises(ValueError, match="text_prototypes"):
        run_search(*args, prototypes=str(protos))
    assert len(calls) == 4


def test_a_collapsed_trial_is_never_chosen_even_with_the_best_score(tmp_path) -> None:
    def run(cfg, evaluate_test, make_figures, overwrite):
        i = int(Path(cfg.out_dir).name[1:])
        result = {"meta": {"best_epoch": 1, "epochs_run": 2 if i == 2 else 20,
                           "optimizer_steps": 100, "mean_seconds_per_epoch": 1.0,
                           "collapsed": i == 2, "grl_at_best_epoch": 0.1 * i},
                  "val": {"f1_macro": [0.1, 0.2, 0.99, 0.3][i], "accuracy": 0.5}}
        out = Path(cfg.out_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "config.json").write_text(json.dumps(asdict(cfg)), encoding="utf-8")
        (out / "results.json").write_text(json.dumps(result), encoding="utf-8")
        return result

    best = tmp_path / "best.yaml"
    table = run_search(spec(tmp_path), run, best)
    assert table["collapsed"].tolist() == [False, False, True, False]
    assert table["grl_at_best_epoch"].tolist() == pytest.approx([0.0, 0.1, 0.2, 0.3])
    chosen = yaml.safe_load(best.read_text(encoding="utf-8"))
    assert chosen["lr_head"] == sample_trials(spec(tmp_path))[3]["lr_head"]     # trial 3, not 2
    assert "3 not collapsed" in best.read_text(encoding="utf-8")


def test_all_collapsed_writes_no_best_config(tmp_path) -> None:
    def run(cfg, evaluate_test, make_figures, overwrite):
        result = {"meta": {"best_epoch": 1, "epochs_run": 2, "optimizer_steps": 1,
                           "mean_seconds_per_epoch": 1.0, "collapsed": True},
                  "val": {"f1_macro": 0.9, "accuracy": 0.5}}
        out = Path(cfg.out_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "config.json").write_text(json.dumps(asdict(cfg)), encoding="utf-8")
        (out / "results.json").write_text(json.dumps(result), encoding="utf-8")
        return result

    best = tmp_path / "best.yaml"
    with pytest.raises(SystemExit, match="every trial collapsed"):
        run_search(spec(tmp_path), run, best)
    assert not best.exists()

"""Tests for the result tables and McNemar tests, on small synthetic run folders."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from ml.tools import make_tables as mt


def make_run(root: Path, name: str, arch: str, backbone: str, variant: str, seed: int,
             wrong: tuple[int, ...] = (), val_f1: float = 1.0, **meta) -> Path:
    """A finished run on 40 test images; `wrong` are the images it gets wrong."""
    run = root / name
    run.mkdir(parents=True)
    y = np.arange(40) % 2
    pred = y.copy()
    pred[list(wrong)] = 1 - pred[list(wrong)]
    np.savez(run / "test_predictions.npz", y=y, pred=pred,
             path=np.array([f"p{i}" for i in range(40)]),
             leak_sim=np.where(np.arange(40) < 20, 0.90, 0.96))
    acc = float((pred == y).mean())
    block = {"accuracy": acc, "macro_f1": acc, "auc_macro_ovr": acc, "n": 20,
             "classes_present": 2}
    report = {c: {"precision": acc, "recall": acc, "f1-score": acc, "support": 20.0}
              for c in ("a", "b")}
    test = {**block, "weighted_f1": acc, "strict_clean": block, "strict_clean_097": block,
            "ci95": {"macro_f1": [acc, acc]}, "classes_present": ["a", "b"], "report": report,
            **{f"{m}_{a}": acc for m in ("precision", "recall", "f1")
               for a in ("macro", "weighted")}}
    open_set = {"auroc": 0.9, "fpr_at_tpr": 0.1, "unknown_reject_rate": 0.9}
    results = {"meta": {"arch": arch, "backbone": backbone, "variant": variant, "seed": seed,
                        "params": 1_000_000, "legacy_split": False, "collapsed": False,
                        "selection_window_reached": True, **meta},
               "val": {"macro_f1": val_f1}, "test": test, "open_set_maxcos": open_set,
               "open_set_energy": open_set}
    (run / "results.json").write_text(json.dumps(results), encoding="utf-8")
    return run


def make_set(root: Path) -> None:
    for seed, f1 in ((1, 0.90), (2, 0.99), (3, 0.99)):
        run = make_run(root / "final", f"proto_aug_s{seed}", "protonet", "convnext", "aug", seed,
                       wrong=(seed,), val_f1=f1)
        (run / "openset_softmax.json").write_text(json.dumps(
            {"auroc": 0.95, "fpr_at_tpr": 0.05, "unknown_reject_rate": 0.95}), encoding="utf-8")
    make_run(root / "baselines", "resnet50_aug_s1", "linear", "resnet50.a1_in1k", "aug", 1,
             wrong=tuple(range(10, 22)))


def test_mcnemar_counts_and_exact_p():
    a = np.array([True] * 8 + [False] * 2)
    b = np.array([False] * 5 + [True] * 3 + [False] * 2)
    only_a, only_b, p = mt.mcnemar(a, b)
    assert (only_a, only_b) == (5, 0)
    assert p == pytest.approx(2 * 0.5 ** 5)
    assert mt.mcnemar(a, a)[2] == 1.0


def test_holm_is_monotone_and_capped():
    assert mt.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert mt.holm([0.6, 0.9]) == [1.0, 1.0]


def test_best_seed_comes_from_validation_with_the_lower_seed_on_a_tie(tmp_path):
    make_set(tmp_path)
    runs = mt.load_runs([tmp_path / "final"])
    assert mt.best_by_validation(runs)["seed"] == 2


def test_tables_are_written_from_the_run_folders(tmp_path):
    make_set(tmp_path)
    out = tmp_path / "tables"
    mt.main(["--runs", str(tmp_path / "final"), str(tmp_path / "baselines"),
             "--times", str(tmp_path / "none.json"), "--out", str(out),
             "--shortcut", str(tmp_path / "none.json"),
             "--fig-root", str(tmp_path / "figs"), "--allow-partial"])
    text = (out / "tables.md").read_text(encoding="utf-8")
    assert "seed 2" in text and "TODO" in text            # no timing file
    assert "0.9750 ± 0.0000" in text                      # three seeds, one error each
    best = (out / "mcnemar_best.csv").read_text(encoding="utf-8").splitlines()
    assert len(best) == 1 + 3                             # 1 comparison on 3 test sets
    assert (out / "mcnemar_all.csv").read_text(encoding="utf-8").count("ResNet50") == 9
    assert (tmp_path / "figs" / "proto_aug_s2" / "classification_report.png").exists()


def test_other_test_images_are_refused(tmp_path):
    make_set(tmp_path)
    run = tmp_path / "baselines" / "resnet50_aug_s1"
    z = dict(np.load(run / "test_predictions.npz"))
    z["path"] = z["path"][::-1]
    np.savez(run / "test_predictions.npz", **z)
    runs = mt.load_runs([tmp_path / "final", tmp_path / "baselines"])
    with pytest.raises(ValueError, match="not those"):
        mt.mcnemar_table([runs[0]], [runs[-1]])


def test_an_incomplete_set_of_models_stops_the_tables(tmp_path):
    make_set(tmp_path)
    runs = mt.load_runs([tmp_path / "final", tmp_path / "baselines"])
    with pytest.raises(ValueError, match="BioCLIP zero-shot: 0 runs"):
        mt.check_complete(runs)


def test_a_run_that_never_reached_the_window_stops_the_tables(tmp_path):
    make_run(tmp_path, "x", "protonet", "c", "aug", 1, selection_window_reached=False)
    with pytest.raises(ValueError, match="selection window"):
        mt.load_runs([tmp_path])


def make_shortcut(runs: list[dict]) -> dict:
    """A background check of the proposed runs only."""
    def block(value):
        out = {"accuracy": value, "macro_f1": value, "per_source_accuracy": {"s": value}}
        return {**out, "visible": out}

    entries = [{"model": r["model"], "variant": r["variant"], "seed": r["seed"],
                "checkpoint_sha256": "x",
                "conditions": {k: block(0.5 + 0.1 * r["seed"]) for k in mt.SHORTCUT_COLUMNS}}
               for r in runs if r["model"] == mt.PROPOSED]
    seen = {k: {"median": 0.5, "images_at_least_min": 7} for k in mt.REMOVAL}
    return {"runs": entries,
            "meta": {"split_sha256": "a", "images": 40, "left_out_no_mask": 0,
                     "visible_background": seen},
            "reference": {"chance, all species": {
                "accuracy": 0.05, "macro_f1": None, "per_source_accuracy": {"s": 0.05}}}}


def test_shortcut_tables_take_each_run_from_the_check_and_mark_missing_ones(tmp_path):
    make_set(tmp_path)
    runs = mt.load_runs([tmp_path / "final", tmp_path / "baselines"])
    shortcut = make_shortcut(runs)
    proposed = f"{mt.PROPOSED} (aug)"

    table = mt.shortcut_table(runs, shortcut, "accuracy").set_index("model")
    assert table.loc[proposed, "photo, leaf greyed"] == "0.7000 ± 0.1000"
    assert table.loc["ResNet50", "photo, leaf greyed"] == mt.TODO       # not in the check
    assert table.loc["no image: chance, all species", "original photo"] == "0.0500"
    f1 = mt.shortcut_table(runs, shortcut, "macro_f1").set_index("model")
    assert f1.loc["no image: chance, all species", "original photo"] == "-"
    by_source = mt.shortcut_source_table(runs, shortcut)
    assert by_source[by_source["model"] == proposed]["s"].tolist() == ["0.7000 ± 0.1000"] * 3
    visible = mt.shortcut_visible_table(runs, shortcut)
    assert "photo, leaf greyed (n = 7), accuracy" in visible.columns
    assert "40 test images" in mt.shortcut_note(shortcut)
    for table in (mt.shortcut_table(runs, None, "accuracy"), mt.shortcut_source_table(runs, None),
                  mt.shortcut_visible_table(runs, None)):
        assert table["model"].tolist() == [mt.TODO]


def test_a_stale_background_check_is_refused(tmp_path):
    make_set(tmp_path)
    runs = mt.load_runs([tmp_path / "final"])
    shortcut = make_shortcut(runs)
    mt.check_shortcut(runs, shortcut)                      # no checkpoint to compare: accepted
    (runs[0]["dir"] / "best.pt").write_bytes(b"newer")
    with pytest.raises(ValueError, match="another checkpoint"):
        mt.check_shortcut(runs, shortcut)
    (runs[0]["dir"] / "best.pt").unlink()
    (runs[0]["dir"] / "provenance.json").write_text(json.dumps({"split": "b"}), encoding="utf-8")
    with pytest.raises(ValueError, match="another split"):
        mt.check_shortcut(runs, shortcut)

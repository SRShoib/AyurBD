"""Leakage sensitivity statistics (dose-response, class-matched comparison, group bootstrap)."""
from __future__ import annotations

import numpy as np
import pytest

from ayurleaf.leak import dose_response, matched_comparison


def test_dose_response_bins_by_similarity_and_ignores_nan() -> None:
    sim = np.array([0.5, 0.92, 0.96, 0.976, 0.99, 0.99, np.nan])
    ok = np.array([0, 1, 1, 1, 1, 0, 1])
    rows = {r["lo"]: r for r in dose_response(sim, ok)}
    assert rows[0.0]["n"] == 1 and rows[0.0]["accuracy"] == 0.0
    assert rows[0.9]["accuracy"] == 1.0 and rows[0.95]["n"] == 1 and rows[0.975]["n"] == 1
    assert rows[0.98]["n"] == 2 and rows[0.98]["accuracy"] == 0.5 and rows[0.98]["hi"] is None
    assert sum(r["n"] for r in rows.values()) == 6


def make(seed=0, n_groups=60):
    rng = np.random.default_rng(seed)
    g = np.repeat(np.arange(n_groups), 4)
    y = np.repeat(rng.integers(0, 3, n_groups), 4)          # a group has one class
    return {"y": y, "group": g}


def test_matched_accuracy_reweights_the_clean_test_to_the_leak_class_mix() -> None:
    leak, clean = make(1), make(2)
    # class 0: clean accuracy 1.0; class 1: 0.0; class 2: 0.5. The leak images are all class 0.
    leak["y"] = np.zeros_like(leak["y"])
    leak["correct"] = np.ones(len(leak["y"]), bool)
    half = np.arange(len(clean["y"])) % 2 == 0
    clean["correct"] = np.where(clean["y"] == 0, True, np.where(clean["y"] == 1, False, half))
    out = matched_comparison(leak, clean, 3, n_boot=200, seed=0)
    assert out["leak_accuracy"] == 1.0 and out["reference_matched_accuracy"] == pytest.approx(1.0)
    assert out["difference"] == pytest.approx(0.0)
    unweighted = float(clean["correct"].mean())
    assert unweighted < 0.9                                   # the plain clean accuracy is lower


def test_bootstrap_interval_contains_the_estimate_and_is_reproducible() -> None:
    leak, clean = make(3, 20), make(4, 80)
    rng = np.random.default_rng(5)
    leak["correct"] = rng.random(len(leak["y"])) < 0.9
    clean["correct"] = rng.random(len(clean["y"])) < 0.7
    a = matched_comparison(leak, clean, 3, n_boot=300, seed=7)
    b = matched_comparison(leak, clean, 3, n_boot=300, seed=7)
    assert a == b
    lo, hi = a["difference_ci95"]
    assert lo <= a["difference"] <= hi and hi - lo > 0
    assert a["n_leak"] == len(leak["y"]) and a["n_leak_groups"] == 20


def test_strict_clean_metrics_use_only_images_below_the_threshold() -> None:
    from ayurleaf.evaluate import strict_clean_metrics

    y = np.array([0, 0, 1, 1, 2, 2])
    probs = np.eye(3)[np.array([0, 0, 1, 0, 2, 1])]          # last two + the 4th are wrong
    sim = np.array([0.5, 0.96, 0.7, 0.94, 0.99, 0.97])       # only indices 0, 2, 3 are < 0.95
    out = strict_clean_metrics({"y": y, "probs": probs, "leak_sim": sim}, ["a", "b", "c"])
    assert out["n"] == 3 and out["n_removed"] == 3 and out["classes_present"] == 2
    assert out["accuracy"] == pytest.approx(2 / 3)
    assert out["macro_f1"] == pytest.approx(2 / 3)   # F1 of a and of b are both 2/3
    assert out["auc_macro_ovr"] == pytest.approx(0.75)      # hand-computed, both classes 0.75


def test_matched_comparison_reports_classes_without_reference_and_uses_a_fixed_seed() -> None:
    leak = {"y": np.array([0, 0, 1, 1]), "correct": np.array([1, 1, 1, 0], bool),
            "group": np.array([100, 100, 101, 102])}
    ref = {"y": np.array([0, 0, 0, 2]), "correct": np.array([1, 0, 1, 1], bool),
           "group": np.array([1, 2, 3, 4])}                       # no class-1 reference image
    a = matched_comparison(leak, ref, 3, n_boot=100)
    b = matched_comparison(leak, ref, 3, n_boot=100)
    assert a == b and a["seed"] == 0
    assert a["classes_without_reference"] == [1] and a["leak_images_without_reference"] == 2
    assert a["reference_matched_accuracy"] == pytest.approx(2 / 3)   # class 0 only
    assert a["leak_accuracy"] == pytest.approx(3 / 4)


def test_groups_shared_by_leak_and_reference_images_are_resampled_together() -> None:
    # one group holds the only leak image and the only reference image: every bootstrap
    # resample that contains the leak image must contain the reference image too
    leak = {"y": np.array([0]), "correct": np.array([True]), "group": np.array([7])}
    ref = {"y": np.array([0, 0]), "correct": np.array([False, True]), "group": np.array([7, 8])}
    out = matched_comparison(leak, ref, 1, n_boot=300)
    assert out["n_leak_groups"] == 1 and out["n_reference"] == 2
    lo, hi = out["reference_matched_accuracy_ci95"]
    assert 0.0 <= lo <= hi <= 1.0 and out["difference_ci95"][1] <= 1.0


def test_strict_clean_edge_cases_and_same_class_headline() -> None:
    from ayurleaf.evaluate import strict_clean_metrics

    y = np.array([0, 0, 1, 1, 2, 2])
    probs = np.eye(3)[np.array([0, 0, 1, 0, 2, 1])]
    names = ["a", "b", "c"]
    out = strict_clean_metrics({"y": y, "probs": probs,
                                "leak_sim": np.array([0.5, 0.96, 0.7, 0.94, 0.99, 0.98])}, names)
    assert out["n_per_class"] == {"a": 1, "b": 2} and out["classes_present"] == 2
    assert out["same_classes"]["n"] == 4                      # class c is not in the strict subset
    assert out["same_classes"]["accuracy"] == pytest.approx(3 / 4)
    none = strict_clean_metrics({"y": y, "probs": probs, "leak_sim": np.full(6, 0.99)}, names)
    assert none["n"] == 0 and np.isnan(none["accuracy"]) and none["n_per_class"] == {}
    with pytest.raises(ValueError, match="NaN"):
        strict_clean_metrics({"y": y, "probs": probs,
                              "leak_sim": np.array([0.5, np.nan, 0.7, 0.9, 0.9, 0.9])}, names)


def _strict_toy():
    """Two classes: 'big' has 35 images below 0.95, 'small' has 5; one image of each is above."""
    y = np.array([0] * 36 + [1] * 6)
    sim = np.r_[np.full(35, 0.5), 0.96, np.full(5, 0.5), 0.99]
    probs = np.tile([0.9, 0.1], (42, 1))
    probs[36:40] = [0.1, 0.9]                    # four of the five small-class images are right
    return y, probs, sim


def test_per_class_strict_results_need_at_least_30_images_at_that_cut() -> None:
    from ayurleaf.evaluate import strict_clean_metrics

    y, probs, sim = _strict_toy()
    out = strict_clean_metrics({"y": y, "probs": probs, "leak_sim": sim}, ["big", "small"])
    assert out["min_per_class"] == 30 and list(out["per_class"]) == ["big"]
    assert out["per_class"]["big"]["n"] == 35 and out["per_class"]["big"]["accuracy"] == 1.0
    assert out["per_class_omitted"] == {"small": 5}
    # the same data at the 0.97 cut: the 0.96 'big' image is now kept, so n changes to 36
    out97 = strict_clean_metrics({"y": y, "probs": probs, "leak_sim": sim}, ["big", "small"],
                                 threshold=0.97)
    assert out97["per_class"]["big"]["n"] == 36 and out97["n_removed"] == 1


def test_caveat_classes_carry_their_caveat() -> None:
    from ayurleaf.evaluate import strict_clean_metrics

    y, probs, sim = _strict_toy()
    names = ["Eclipta prostrata", "Other"]
    out = strict_clean_metrics({"y": y, "probs": probs, "leak_sim": sim}, names)
    assert "caveat" in out["per_class"]["Eclipta prostrata"]


def test_strict_clean_gets_bootstrap_intervals_when_groups_are_given() -> None:
    from ayurleaf.evaluate import strict_clean_metrics

    y, probs, sim = _strict_toy()
    res = {"y": y, "probs": probs, "leak_sim": sim, "group": np.arange(42) // 2}
    out = strict_clean_metrics(res, ["big", "small"], n_boot=100)
    ci = out["ci95"]
    assert ci["n_groups"] > 1 and ci["n_boot"] == 100
    assert ci["accuracy"][0] <= out["accuracy"] <= ci["accuracy"][1]
    assert strict_clean_metrics(res, ["big", "small"])["ci95"] is None
    assert out["per_class"]["big"]["n_groups"] == 18        # 36 images in groups of two

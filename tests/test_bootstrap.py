"""Group bootstrap intervals and the weighted metric core they rely on."""
from __future__ import annotations

import numpy as np
import pytest

from ayurleaf.bootstrap import METRICS, WeightedMetrics, group_bootstrap
from ayurleaf.evaluate import full_metrics


def _toy(n: int = 90, k: int = 4, seed: int = 0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, k, n)
    logits = rng.normal(0, 1, (n, k))
    logits[np.arange(n), y] += 1.2
    probs = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
    return y, probs


def test_weighted_metrics_with_unit_weights_equal_full_metrics() -> None:
    y, probs = _toy()
    names = list("abcd")
    ref = full_metrics({"y": y, "probs": probs}, names)
    got = WeightedMetrics(y, probs)(np.ones(len(y)))
    assert got["accuracy"] == pytest.approx(ref["accuracy"])
    assert got["macro_f1"] == pytest.approx(ref["macro_f1"])
    assert got["auc_macro_ovr"] == pytest.approx(ref["auc_macro_ovr"])


def test_weighted_metrics_match_repeating_images_and_handle_ties() -> None:
    y, probs = _toy(60)
    probs[:10] = probs[0]                                  # exact score ties
    w = np.random.default_rng(1).integers(0, 4, len(y)).astype(float)
    rep = np.repeat(np.arange(len(y)), w.astype(int))
    ref = full_metrics({"y": y[rep], "probs": probs[rep]}, list("abcd"))
    got = WeightedMetrics(y, probs)(w)
    assert got["accuracy"] == pytest.approx(ref["accuracy"])
    assert got["macro_f1"] == pytest.approx(ref["macro_f1"])
    assert got["auc_macro_ovr"] == pytest.approx(ref["auc_macro_ovr"])


def test_class_absent_after_resampling_is_skipped_not_zero() -> None:
    y = np.array([0, 0, 1, 1])
    probs = np.array([[.9, .1], [.8, .2], [.2, .8], [.1, .9]])
    got = WeightedMetrics(y, probs)(np.array([1.0, 1.0, 0.0, 0.0]))
    assert got["macro_f1"] == pytest.approx(1.0)           # class 1 has no weight: not averaged
    assert np.isnan(got["auc_macro_ovr"])                  # no negatives left for class 0
    assert all(np.isnan(v) for v in WeightedMetrics(y, probs)(np.zeros(4)).values())


def test_bootstrap_is_seeded_and_brackets_the_point_estimate() -> None:
    y, probs = _toy(120)
    group = np.arange(len(y)) // 3
    a = group_bootstrap(y, probs, group, n_boot=200, seed=0)
    b = group_bootstrap(y, probs, group, n_boot=200, seed=0)
    assert a == b and a["n_groups"] == 40 and a["n_boot"] == 200
    for m in METRICS:
        lo, hi = a["ci95"][m]
        assert lo <= a["point"][m] <= hi
    assert group_bootstrap(y, probs, group, n_boot=200, seed=1)["ci95"] != a["ci95"]


def test_big_groups_give_wider_intervals_than_singletons() -> None:
    y = np.zeros(120, dtype=int)
    block = np.arange(120) // 20
    probs = np.where((block % 2 == 0)[:, None], [[0.9, 0.1]], [[0.1, 0.9]])   # right in 3 blocks
    single = group_bootstrap(y, probs, np.arange(120), n_boot=300)["ci95"]["accuracy"]
    blocks = group_bootstrap(y, probs, block, n_boot=300)["ci95"]["accuracy"]
    assert blocks[1] - blocks[0] > single[1] - single[0]


def test_single_group_gives_nan_interval() -> None:
    y, probs = _toy(20)
    out = group_bootstrap(y, probs, np.zeros(20, dtype=int), n_boot=50)
    assert out["n_groups"] == 1 and np.isnan(out["ci95"]["accuracy"]).all()

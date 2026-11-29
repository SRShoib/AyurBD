"""Closed-set metrics when the test set covers only some training classes (LODO)."""
from __future__ import annotations

import math

import numpy as np
from sklearn.metrics import f1_score

from ayurleaf.metrics import closed_set

NAMES = [f"c{i}" for i in range(10)]


def test_macro_f1_uses_present_classes_only() -> None:
    # 10 training classes, test has only classes 2 and 5; one error predicts absent class 7
    y = np.array([2, 2, 2, 2, 5, 5, 5, 5])
    p = np.array([2, 2, 2, 7, 5, 5, 5, 2])
    r = closed_set({"y": y, "pred": p}, NAMES)
    assert r["classes_present"] == ["c2", "c5"]
    assert math.isclose(r["macro_f1"], f1_score(y, p, labels=[2, 5], average="macro"))
    assert r["macro_f1"] > 0.8
    assert r["macro_f1_all_classes"] < 0.2  # the old behaviour: absent classes count as 0
    assert len(r["confusion_matrix"]) == 10  # full label space kept


def test_all_classes_present_matches_plain_macro_f1() -> None:
    rng = np.random.default_rng(0)
    y = np.repeat(np.arange(10), 5)
    p = np.where(rng.random(50) < 0.8, y, rng.integers(0, 10, 50))
    r = closed_set({"y": y, "pred": p}, NAMES)
    assert math.isclose(r["macro_f1"], r["macro_f1_all_classes"])


def test_empty_set_returns_nan_without_error() -> None:
    r = closed_set({"y": np.array([], dtype=int), "pred": np.array([], dtype=int)}, NAMES)
    assert r["n"] == 0 and math.isnan(r["macro_f1"])

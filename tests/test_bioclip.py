"""Tests for the BioCLIP rows, on synthetic features (no BioCLIP weights needed)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ayurleaf.config import Config
from ml.tools import bioclip as bc


def features(n_per_class: int = 40, seed: int = 0) -> tuple[torch.Tensor, np.ndarray]:
    """Three well separated classes in 3-D."""
    rng = np.random.default_rng(seed)
    y = np.repeat(np.arange(3), n_per_class)
    x = np.eye(3)[y] * 5 + rng.normal(0, 0.2, (len(y), 3))
    return torch.tensor(x, dtype=torch.float32), y


def small_cfg() -> Config:
    return Config(batch_size=8, patience=3, schedule_epochs=4, warmup_epochs=1)


def test_predictions_hold_max_softmax_as_the_open_set_score():
    res = bc.predictions(torch.tensor([[2.0, 0.0], [0.0, 1.0]]), np.array([0, 1]), np.zeros(2))
    assert res["pred"].tolist() == [0, 1]
    np.testing.assert_allclose(res["maxcos"], res["probs"].max(1))


def test_the_head_learns_and_best_epoch_counts_from_the_window():
    x, y = features()
    head, history, best = bc.fit_head(x, torch.from_numpy(y), x, y, 3, 1e-1, small_cfg(),
                                      epochs=50, best_from_epoch=6, balanced=True)
    assert history[-1]["val_acc"] == 1.0
    assert best >= 6 and len(history) == best + 3           # patience starts in the window
    with torch.no_grad():
        assert (head(x).argmax(1).numpy() == y).all()


def test_a_run_folder_gets_test_and_open_set_results(tmp_path: Path):
    x, y = features(10)
    head = torch.nn.Linear(3, 3)
    with torch.no_grad():
        head.weight.copy_(torch.eye(3))
        head.bias.zero_()
        known = bc.predictions(head(x), y, np.zeros_like(y))
        unknown = bc.predictions(head(torch.zeros(6, 3)), -np.ones(6, dtype=int),
                                 np.zeros(6, dtype=int))
    frame = pd.DataFrame({"path": [f"p{i}" for i in range(len(y))], "group": np.arange(len(y)),
                          "leak_sim": np.full(len(y), 0.5)})
    frames = {"val": frame, "test": frame, "leak": frame, "unknown": frame.head(6)}
    preds = {"val": known, "test": known, "leak": known, "unknown": unknown}
    res = bc.write_run(tmp_path / "probe", Config(bootstrap_n=0), {"arch": "bioclip_linear"},
                       ["a", "b", "c"], ["src"], frames, preds, [], str(tmp_path / "figs"))
    assert res["test"]["accuracy"] == 1.0
    assert res["test"]["strict_clean"]["n"] == len(y)
    assert res["open_set_maxcos"]["auroc"] == 1.0
    assert res["leak_sensitivity"]["matched"]["difference"] == 0.0
    saved = json.loads((tmp_path / "probe" / "results.json").read_text(encoding="utf-8"))
    assert "test" in saved
    assert np.load(tmp_path / "probe" / "test_predictions.npz")["path"].tolist()[:2] == ["p0", "p1"]

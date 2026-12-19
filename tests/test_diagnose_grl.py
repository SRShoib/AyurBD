"""CPU test of the per-step stability diagnostic on a tiny synthetic dataset."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from ayurleaf.config import Config
from ml.tools.diagnose_grl import (
    PROBE_GRL,
    STEP_COLUMNS,
    arms,
    diagnose,
    epoch_summary,
    plot_runs,
)

SPECIES = ["Alpha a", "Beta b", "Gamma c", "Delta d"]
COLOURS = [(200, 40, 40), (40, 200, 40), (40, 40, 200), (200, 200, 40)]


@pytest.fixture()
def split_path(tmp_path):
    """4 species x 20 images over 2 sources; train / val / test (test must never be read)."""
    rng = np.random.default_rng(0)
    rows = []
    for s, (name, col) in enumerate(zip(SPECIES, COLOURS, strict=True)):
        for i in range(20):
            path = tmp_path / "img" / f"s{s}_{i}.png"
            path.parent.mkdir(exist_ok=True, parents=True)
            arr = np.clip(np.array(col) + rng.normal(0, 25, (30, 40, 3)), 0, 255).astype(np.uint8)
            Image.fromarray(arr).save(path)
            split = "train" if i < 12 else ("val" if i < 16 else "test")
            rows.append(dict(path=path.as_posix(), species=name, source=f"D{i % 2}",
                             group=f"g{s}_{i // 2}", role="class", split=split))
    out = tmp_path / "split.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    return out


def tiny_cfg(tmp_path, split, **kw) -> Config:
    base = dict(split=str(split), variant="orig", backbone="resnet18", pretrained=False,
                img_size=32, epochs=2, batch_size=8, num_workers=0, amp=False, embed_dim=16,
                use_text_prototypes=False, out_dir=str(tmp_path / "run"), seed=1,
                warmup_epochs=1, schedule_epochs=2)      # GRL off in epoch 1, ramps in epoch 2
    base.update(kw)
    return Config(**base)


def test_logs_every_step_and_the_grl_ramp(tmp_path, split_path) -> None:
    out = tmp_path / "on"
    frame = diagnose(tiny_cfg(tmp_path, split_path), out)
    assert list(frame.columns) == STEP_COLUMNS
    assert len(frame) == 2 * (48 // 8)                  # 2 epochs x (4 species x 12) / batch 8
    assert frame["finite"].all()
    assert frame["grl"].iloc[0] == 0.0 and frame["grl"].is_monotonic_increasing
    warm = frame["epoch"] == 1
    assert (frame.loc[warm, "grl"] == 0).all() and frame.loc[warm, "domain"].isna().all()
    assert (frame.loc[~warm, "grl"].iloc[1:] > 0).all() and frame.loc[~warm, "grl"].max() <= 0.5
    assert frame.loc[~warm, "domain"].iloc[1:].notna().all() and (frame["grad_domain"] > 0).any()
    assert frame["logit_scale"].iloc[0] == pytest.approx(math.exp(frame["logit_scale_raw"].iloc[0]))
    assert (frame["feat_norm"] > 0).all()
    for name in ("steps.csv", "epochs.csv", "config.json"):
        assert (out / name).exists()
    summary = epoch_summary(frame, pd.read_csv(out / "epochs.csv"))
    assert list(summary["epoch"]) == [1, 2] and {"val_macro_f1", "domain_max"} <= set(summary)
    assert {"dom_acc_train", "val_domain_acc"} <= set(summary)
    assert summary["val_domain_acc"].between(0, 1).all()


def test_without_source_invariance_has_no_domain_signal(tmp_path, split_path) -> None:
    frame = diagnose(tiny_cfg(tmp_path, split_path, use_domain=False), tmp_path / "off")
    assert (frame["grl"] == 0).all() and frame["domain"].isna().all()
    assert (frame["grad_domain"] == 0).all()


def test_existing_run_is_refused_and_figure_is_written(tmp_path, split_path) -> None:
    out = tmp_path / "on"
    frame = diagnose(tiny_cfg(tmp_path, split_path), out)
    with pytest.raises(FileExistsError):
        diagnose(tiny_cfg(tmp_path, split_path), out)
    plot_runs({"grl_on": frame, "grl_off": frame}, tmp_path / "fig" / "diagnostic.png")
    assert (tmp_path / "fig" / "diagnostic.png").stat().st_size > 1000


def test_probe_arm_trains_the_domain_head_without_a_reversal(tmp_path, split_path) -> None:
    frame = diagnose(tiny_cfg(tmp_path, split_path), tmp_path / "probe", probe=True)
    assert (frame["grl"] == PROBE_GRL).all()
    assert frame["dom_acc"].between(0, 1).all() and frame["dom_acc"].notna().all()
    assert (frame["grad_domain"] > 0).any()


def test_arms_cover_the_seeds_the_stress_run_the_probe_and_the_long_run() -> None:
    import argparse
    a = argparse.Namespace(seeds=[1, 2, 3], lambda_domain=0.3, stress_lambda=0.5, long_epochs=20)
    plan = arms(a)
    assert [n for n, _o, _p in plan] == ["fix_l0.3_s1", "fix_l0.3_s2", "fix_l0.3_s3",
                                         "stress_l0.5_s1", "probe_noreversal_s1", "long20_l0.5_s1"]
    assert [p for _n, _o, p in plan] == [False] * 4 + [True, False]
    assert plan[-1][1]["epochs"] == 20 and plan[3][1]["lambda_domain"] == 0.5
    assert len(arms(argparse.Namespace(**{**vars(a), "long_epochs": 0}))) == 5

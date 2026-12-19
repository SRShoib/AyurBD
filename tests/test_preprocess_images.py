"""The full preprocessing run: outputs, resume and the variant manifests."""
from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from ayurleaf.data import load_split, resolve_variant
from ayurleaf.preprocess import PreprocessConfig
from ml.tools import preprocess_images as pi
from ml.tools.preprocess_images import group_table, output_paths, review_flags, run

CFG = PreprocessConfig(size=64, max_side=128)


def dataset(root) -> pd.DataFrame:
    rows = []
    for i, split in enumerate(["train", "train", "val", "test", "unknown"]):
        path = f"data/raw/S/label {i % 2}/img ({i}).png"
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        arr = np.full((60, 80, 3), 232, np.uint8)
        arr[15:45, 20:60] = (40, 140, 50)
        Image.fromarray(arr).save(root / path)
        rows.append({"path": path, "species": "u" if split == "unknown" else "a", "source": "S",
                     "group": f"g{i}", "role": "unknown_test" if split == "unknown" else "class",
                     "split": split})
    return pd.DataFrame(rows)


def counting_mask(calls: list):
    def mask(img: Image.Image) -> np.ndarray:
        calls.append(1)
        return np.zeros((img.height, img.width), np.uint8)

    return mask


def test_run_writes_every_split_row_resumes_and_redoes_on_a_new_config(tmp_path) -> None:
    split, calls = dataset(tmp_path), []
    m = run(split, "pre", CFG, tmp_path, "data/processed", mask_fn=counting_mask(calls))
    assert len(calls) == 5 and len(m) == 5 and set(m["split"]) == set(split["split"])
    assert all(Image.open(tmp_path / p).size == (64, 64) for p in m["path"])
    assert {"src_path", "path", "status", "u2net_coverage", "flags", "cfg_sha"} <= set(m.columns)
    assert (m["status"] == "ok").all() and m["flags"].str.contains("u2net_empty").all()

    (tmp_path / m["path"].iloc[0]).unlink()                   # a missing file is made again
    run(split, "pre", CFG, tmp_path, "data/processed", mask_fn=counting_mask(calls))
    assert len(calls) == 6
    run(split, "pre", replace(CFG, clahe_clip=2.0), tmp_path, "data/processed",
        mask_fn=counting_mask(calls))
    assert len(calls) == 11 and not list((tmp_path / "data").rglob("*.tmp"))


def test_going_back_to_an_earlier_config_never_reuses_its_files(tmp_path) -> None:
    split, calls, other = dataset(tmp_path), [], replace(CFG, clahe_clip=2.0)
    for cfg in (CFG, other, CFG):                                     # A, B, A
        m = run(split, "pre", cfg, tmp_path, "data/processed", mask_fn=counting_mask(calls))
    assert len(calls) == 15 and m["run_key"].nunique() == 1
    run(split, "pre", CFG, tmp_path, "data/processed", mask_fn=counting_mask(calls))
    assert len(calls) == 15                                           # same key: resumed


def test_new_weights_redo_and_a_failed_run_removes_the_old_manifest(tmp_path, monkeypatch) -> None:
    split, calls = dataset(tmp_path), []
    monkeypatch.setattr(pi, "weights_sha256", lambda model: "one")
    run(split, "pre", CFG, tmp_path, "data/processed", mask_fn=counting_mask(calls))
    old = tmp_path / "data/processed/preprocessed_manifest.csv"
    old.write_text("stale", encoding="utf-8")
    monkeypatch.setattr(pi, "weights_sha256", lambda model: "two")
    (tmp_path / split["path"].iloc[2]).write_bytes(b"not an image")
    with pytest.raises(RuntimeError):
        run(split, "pre", CFG, tmp_path, "data/processed", mask_fn=counting_mask(calls))
    assert len(calls) == 9 and not old.exists()                       # 5 + the 4 readable ones


def test_worker_processes_write_the_same_files(tmp_path) -> None:
    split = dataset(tmp_path)
    m = run(split, "raw512", CFG, tmp_path, "data/processed", workers=2)
    assert m["src_path"].tolist() == split["path"].tolist()
    assert all((tmp_path / p).exists() for p in m["path"])


def test_the_output_root_may_not_be_inside_the_raw_data(tmp_path) -> None:
    split = dataset(tmp_path)
    with pytest.raises(ValueError, match="must not be inside"):
        run(split, "raw512", CFG, tmp_path, "data/raw/out")
    assert not (tmp_path / "data/raw/out").exists()


def test_group_table(tmp_path) -> None:
    m = run(dataset(tmp_path), "pre", CFG, tmp_path, "data/processed", mask_fn=counting_mask([]))
    t = group_table(m)
    assert t["images"].sum() == 5 and {"fallback", "added_green_share"} <= set(t.columns)


def test_manifests_resolve_both_variants(tmp_path) -> None:
    split = dataset(tmp_path)
    for variant, name in (("raw512", "raw.csv"), ("pre", "pre.csv")):
        m = run(split, variant, CFG, tmp_path, "data/processed",
                mask_fn=counting_mask([]))
        m.to_csv(tmp_path / name, index=False)
    split.to_csv(tmp_path / "split.csv", index=False)
    cfg = SimpleNamespace(variant="pre", raw_manifest=tmp_path / "raw.csv",
                          pre_manifest=tmp_path / "pre.csv")
    out = resolve_variant(load_split(tmp_path / "split.csv"), cfg)
    assert out["test"]["path"].str.startswith("data/processed/preprocessed/").all()
    cfg.variant = "raw"
    out = resolve_variant(load_split(tmp_path / "split.csv"), cfg)
    assert out["train"]["path"].str.startswith("data/processed/raw512/S/").all()


def test_a_broken_image_stops_the_manifest(tmp_path) -> None:
    split = dataset(tmp_path)
    (tmp_path / split["path"].iloc[2]).write_bytes(b"not an image")
    with pytest.raises(RuntimeError, match="1 images failed"):
        run(split, "pre", CFG, tmp_path, "data/processed", mask_fn=counting_mask([]))
    assert (tmp_path / "data/processed/report/preprocessed_errors.csv").exists()


def test_output_names_never_collide() -> None:
    got = output_paths(["data/raw/S/a/1.jpg", "data/raw/S/a/1.PNG", "data/raw/S/b/1.jpg"], "out")
    assert got["data/raw/S/b/1.jpg"] == "out/S/b/1.jpg"
    assert got["data/raw/S/a/1.jpg"] == "out/S/a/1_jpg.jpg"
    assert got["data/raw/S/a/1.PNG"] == "out/S/a/1_PNG.jpg"


def test_review_flags() -> None:
    assert review_flags({"added_green_share": 0.5, "border_share": 0.6}, 0.0) == (
        "u2net_empty;colour_added_over_30;border_over_50")
    assert review_flags({}, 0.5) == ""

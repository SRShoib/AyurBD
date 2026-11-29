"""Checks on the real manifest in data/processed (skipped when it has not been built).

Run after: python -m ml.tools.build_manifest --config ml/configs/datasets.yaml
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
import yaml

from ayurleaf.config import Config
from ayurleaf.data import load_manifest, make_splits
from ml.tools import build_manifest as bm

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "ml/configs/datasets.yaml"
CFG = bm.load_config(CONFIG)
MANIFEST = ROOT / CFG["outputs"]["manifest"]

pytestmark = pytest.mark.skipif(not MANIFEST.exists(), reason="real manifest not built")


@pytest.fixture(scope="module")
def manifest() -> pd.DataFrame:
    return pd.read_csv(MANIFEST, keep_default_na=False)


@pytest.fixture(scope="module")
def label_map() -> pd.DataFrame:
    return bm.load_label_map(ROOT / CFG["label_map"])


def test_columns(manifest: pd.DataFrame) -> None:
    assert list(manifest.columns) == bm.MANIFEST_COLUMNS
    assert manifest.path.is_unique


def test_all_paths_exist(manifest: pd.DataFrame) -> None:
    missing = [p for p in manifest.path if not (ROOT / p).is_file()]
    assert not missing, missing[:5]


def test_counts_match_expected_minus_skipped(manifest: pd.DataFrame) -> None:
    skipped = pd.read_csv(ROOT / CFG["outputs"]["skipped"], keep_default_na=False)
    for ds in CFG["datasets"]:
        root = ds["root"].rstrip("/") + "/"
        n_skipped = int(skipped.path.str.startswith(root).sum())
        assert (manifest.source == ds["name"]).sum() == ds["expected_count"] - n_skipped, ds["name"]


def test_no_augmented_filenames(manifest: pd.DataFrame) -> None:
    flagged = [p for p in manifest.path if bm.looks_augmented(p)]
    assert not flagged, flagged[:5]


def test_labels_follow_label_map(manifest: pd.DataFrame, label_map: pd.DataFrame) -> None:
    lm = label_map.set_index(["source", "raw_label"])
    keys = list(zip(manifest.source, manifest.raw_label, strict=True))
    assert set(keys) == set(lm.index), "manifest folders and label-map rows differ"
    assert manifest.species.tolist() == [lm.loc[k, "scientific_name"] for k in keys]
    assert manifest.role.tolist() == [lm.loc[k, "role"] for k in keys]


def test_every_raw_folder_is_mapped(label_map: pd.DataFrame) -> None:
    files, _ = bm.scan_datasets(CFG, ROOT)
    bm.apply_label_map(files, label_map)  # raises LabelMapError on an unmapped folder


def test_groups_do_not_mix_species(manifest: pd.DataFrame) -> None:
    assert CFG["phash"]["merge_across_species"] is False
    assert (manifest.groupby("group").species.nunique() == 1).all()


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_real_splits_have_no_group_overlap(seed: int) -> None:
    splits = make_splits(load_manifest(str(MANIFEST)), Config(seed=seed))
    g = {k: set(splits[k].group) for k in ("train", "val", "test", "unknown")}
    for a, b in [("train", "val"), ("train", "test"), ("val", "test"), ("train", "unknown")]:
        assert not g[a] & g[b], (a, b)
    assert set(splits["unknown"].role) == {"unknown_test"}
    for k in ("train", "val", "test"):
        assert (splits[k].role == "class").all()


@pytest.mark.parametrize("source", [d["name"] for d in CFG["datasets"]])
def test_real_lodo_has_no_group_overlap(source: str) -> None:
    splits = make_splits(load_manifest(str(MANIFEST)), Config(holdout_source=source, seed=0))
    held = set(splits["test"].group) | set(splits["dropped"].group)
    for k in ("train", "val"):
        assert not set(splits[k].group) & set(splits["test"].group), (source, k)
        assert (splits[k].source != source).all()
    assert set(splits["dropped"].group) <= held


def test_class_list_matches_manifest(manifest: pd.DataFrame) -> None:
    classes = yaml.safe_load((ROOT / "ml/configs/classes.yaml").read_text(encoding="utf-8"))
    known = set(manifest[manifest.role == "class"].species)
    assert set(classes["classes"]) <= known
    assert set(classes["classes"]) | set(classes["below_min"]) == known
    assert set(classes["unknown_test"]) == set(manifest[manifest.role != "class"].species)

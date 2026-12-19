"""Checks on the real fixed split file (skipped if it has not been made on this machine)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

from ayurleaf.data import load_split

SPLIT = Path("data/processed/split.csv")
META = Path("data/processed/split_meta.json")
pytestmark = pytest.mark.skipif(not (SPLIT.exists() and META.exists()),
                                reason="real split not present")


@pytest.fixture(scope="module")
def split() -> pd.DataFrame:
    return pd.read_csv(SPLIT)


@pytest.fixture(scope="module")
def meta() -> dict:
    return json.loads(META.read_text(encoding="utf-8"))


def test_hash_counts_and_loading_match_the_meta(split, meta) -> None:
    assert hashlib.sha256(SPLIT.read_bytes()).hexdigest() == meta["split_sha256"]
    for name, n in meta["counts"].items():
        assert int((split["split"] == name).sum()) == n
    frames = load_split(SPLIT)
    assert len(frames["leak"]) == meta["counts"]["dropped_leak"] and len(frames["dropped"]) == 0


def test_the_drop_rule_holds_and_excluded_images_are_absent(split, meta) -> None:
    thr = meta["leak_threshold"]
    ev = split[split["orig_split"].isin(["val", "test"])]
    assert ev["leak_sim"].notna().all()
    assert (ev.loc[ev["split"] == "dropped_leak", "leak_sim"] >= thr).all()
    assert (ev.loc[ev["split"] != "dropped_leak", "leak_sim"] < thr).all()
    assert split.loc[split["split"].isin(["train", "unknown"]), "leak_sim"].isna().all()
    excluded = set(pd.read_csv("ml/configs/exclude_images.csv")["path"])
    assert not excluded & set(split["path"])


def test_linked_pairs_share_a_split_and_burst_violations_are_capped(split, meta) -> None:
    design = dict(zip(split["path"], split["orig_split"], strict=True))
    near = pd.read_csv("ml/configs/near_copy_links.csv")
    near = near[near["path_a"].isin(design) & near["path_b"].isin(design)]
    assert all(design[a] == design[b] for a, b in zip(near["path_a"], near["path_b"], strict=True))
    burst = pd.read_csv(meta["burst"]["files"][0])
    burst = burst[burst["path_a"].isin(design) & burst["path_b"].isin(design)]
    bad = sum(design[a] != design[b] for a, b in zip(burst["path_a"], burst["path_b"], strict=True))
    assert bad <= meta["burst"]["links_skipped_by_cap"]


def test_every_class_is_in_every_split_and_groups_never_cross(split) -> None:
    kept = split[(split["role"] == "class") & (split["split"] != "dropped_leak")]
    assert kept.groupby("species")["split"].nunique().eq(3).all()
    assert (split.groupby("group")["orig_split"].nunique() == 1).all()

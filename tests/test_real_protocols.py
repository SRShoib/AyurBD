"""Checks on the real derived splits (skipped if they have not been made on this machine)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

from ayurleaf.data import load_split

ROOT = Path("data/processed/protocols")
SPLIT = Path("data/processed/split.csv")
NAMES = sorted(p.name for p in ROOT.glob("*") if (p / "split.csv").exists())
pytestmark = pytest.mark.skipif(not NAMES, reason="protocol splits not present")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.mark.parametrize("name", NAMES)
def test_held_out_images_never_reach_train_or_val(name) -> None:
    folder = ROOT / name
    meta = json.loads((folder / "split_meta.json").read_text(encoding="utf-8"))
    assert _sha(folder / "split.csv") == meta["split_sha256"]
    assert _sha(SPLIT) == meta["parent_split_sha256"]
    frames = load_split(folder / "split.csv")
    used = pd.concat([frames["train"], frames["val"]])
    if meta["protocol"] == "fewshot":          # holds nothing out: k train images, the rest as main
        main = load_split(SPLIT)
        assert (frames["train"].groupby("species").size() == meta["k"]).all()
        assert set(frames["train"]["path"]) <= set(main["train"]["path"])
        for part in ("val", "test", "unknown"):
            assert set(frames[part]["path"]) == set(main[part]["path"])
        test_groups = set(frames["test"]["group"])
    elif meta["protocol"] == "lodo":
        source = meta["held_out_source"]
        assert source not in set(used["source"]) and set(frames["test"]["source"]) == {source}
        assert set(frames["unknown"]["source"]) <= {source}
        test_groups = set(frames["test"]["group"])
    else:
        held = set(meta["held_out_species"])
        assert not held & (set(used["species"]) | set(frames["test"]["species"]))
        assert set(frames["unknown"]["species"]) == held
        test_groups = set(frames["test"]["group"]) | set(frames["unknown"]["group"])
    assert not set(used["group"]) & test_groups

    aug_meta = folder / "augmented_meta.json"
    if aug_meta.exists():
        assert json.loads(aug_meta.read_text(encoding="utf-8"))["split_sha256"] == meta[
            "split_sha256"]
        aug = pd.read_csv(folder / "augmented_manifest.csv")
        assert set(aug["src_path"]) <= set(frames["train"]["path"])

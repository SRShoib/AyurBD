"""Manifest loading, leakage-safe splits, datasets and transforms."""
from __future__ import annotations

import logging
from collections import Counter

import pandas as pd
import torch
from PIL import Image, ImageOps
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import Dataset, WeightedRandomSampler
from torchvision import transforms as T

log = logging.getLogger(__name__)

REQUIRED_COLUMNS = {"path", "species", "source"}


def load_manifest(path: str) -> pd.DataFrame:
    """Load the merged-dataset manifest.

    Required columns: path, species (scientific name), source (dataset name).
    Optional columns: group — images sharing a group (same leaf,
    near-duplicates) are always kept in the same split to prevent leakage;
    role — "class" or "unknown_test" (defaults to "class").
    """
    df = pd.read_csv(path)
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Manifest is missing columns: {sorted(missing)}")
    df["species"] = df["species"].astype(str).str.strip()
    df["source"] = df["source"].astype(str).str.strip()
    if "group" not in df.columns:
        df["group"] = df["path"]
    if "role" not in df.columns:
        df["role"] = "class"
    return df


def _group_split(df: pd.DataFrame, frac: float, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stratified (by species) and grouped split; returns (rest, held_out)."""
    n_splits = max(2, round(1 / frac))
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    rest_idx, held_idx = next(sgkf.split(df, df["species"], df["group"]))
    return df.iloc[rest_idx].reset_index(drop=True), df.iloc[held_idx].reset_index(drop=True)


def make_splits(df: pd.DataFrame, cfg) -> dict[str, pd.DataFrame]:
    """Build train/val/test/unknown splits.

    - unknown: species listed in cfg.unknown_species, plus every row with
      role == "unknown_test"; never seen in training (open-set test).
    - holdout_source set  -> test = that whole dataset (leave-one-dataset-out).
      Pool images that share a group with any held-out image are removed (they are
      near-duplicates of test images in another dataset) and returned as "dropped".
    - holdout_source None -> grouped stratified random split ("dropped" is empty).
    """
    is_unknown = df["species"].isin(cfg.unknown_species)
    if "role" in df.columns:
        is_unknown |= df["role"].eq("unknown_test")
    unknown = df[is_unknown].reset_index(drop=True)
    known = df[~is_unknown]
    dropped = known.iloc[0:0]

    if cfg.holdout_source:
        if cfg.holdout_source not in set(known["source"]):
            raise ValueError(f"holdout_source '{cfg.holdout_source}' not found in manifest")
        held = known[known["source"] == cfg.holdout_source]
        pool = known[known["source"] != cfg.holdout_source]
        leaks = pool["group"].isin(set(held["group"]))
        dropped = pool[leaks].reset_index(drop=True)
        pool = pool[~leaks]
        if len(dropped):
            log.info("LODO %s: dropped %d pool images that share a group with the test source",
                     cfg.holdout_source, len(dropped))
        test = held[held["species"].isin(set(pool["species"]))].reset_index(drop=True)
        train, val = _group_split(pool.reset_index(drop=True), cfg.val_frac, cfg.seed)
    else:
        trainval, test = _group_split(known.reset_index(drop=True), cfg.test_frac, cfg.seed)
        train, val = _group_split(trainval, cfg.val_frac / (1 - cfg.test_frac), cfg.seed)

    # Classes are defined by training data only.
    seen = set(train["species"])
    val = val[val["species"].isin(seen)].reset_index(drop=True)
    test = test[test["species"].isin(seen)].reset_index(drop=True)
    return {"train": train, "val": val, "test": test, "unknown": unknown, "dropped": dropped}


class LeafDataset(Dataset):
    """Returns (image, class_idx, source_idx). Unknown labels are -1."""

    def __init__(self, df: pd.DataFrame, class_to_idx: dict, source_to_idx: dict, transform):
        self.paths = df["path"].tolist()
        self.labels = [class_to_idx.get(s, -1) for s in df["species"]]
        self.sources = [source_to_idx.get(s, -1) for s in df["source"]]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int):
        with Image.open(self.paths[i]) as im:
            # honour the EXIF orientation tag (set on ~half of BDMedicinalPlant photos), the
            # same way build_manifest does before hashing
            img = ImageOps.exif_transpose(im).convert("RGB")
        return self.transform(img), self.labels[i], self.sources[i]


def build_transforms(img_size: int, mean, std):
    train_tf = T.Compose([
        T.RandomResizedCrop(img_size, scale=(0.5, 1.0)),
        T.RandomHorizontalFlip(),
        T.RandomVerticalFlip(),
        T.RandomRotation(30),
        T.ColorJitter(0.3, 0.3, 0.3, 0.05),
        T.ToTensor(),
        T.Normalize(mean, std),
        T.RandomErasing(p=0.25),
    ])
    eval_tf = T.Compose([
        T.Resize(int(img_size * 1.14)),
        T.CenterCrop(img_size),
        T.ToTensor(),
        T.Normalize(mean, std),
    ])
    return train_tf, eval_tf


def balanced_sampler(labels: list[int]) -> WeightedRandomSampler:
    """Sample each class equally often, regardless of how many images it has."""
    counts = Counter(labels)
    weights = torch.tensor([1.0 / counts[y] for y in labels], dtype=torch.double)
    return WeightedRandomSampler(weights, num_samples=len(labels), replacement=True)

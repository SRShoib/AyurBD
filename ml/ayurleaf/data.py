"""Manifest loading, the fixed split, data variants, datasets and transforms."""
from __future__ import annotations

import hashlib
import json
import logging
from collections import Counter
from pathlib import Path

import pandas as pd
import torch
from PIL import Image, ImageOps
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import Dataset, WeightedRandomSampler
from torchvision import transforms as T

from .preprocess import DEFAULT_FILL, letterbox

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
        train, val = _group_split(pool.reset_index(drop=True), cfg.val_frac, cfg.split_seed)
    else:
        trainval, test = _group_split(known.reset_index(drop=True), cfg.test_frac, cfg.split_seed)
        train, val = _group_split(trainval, cfg.val_frac / (1 - cfg.test_frac), cfg.split_seed)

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


class Letterbox:
    """Torchvision-style transform: aspect-preserving resize + constant padding to a square."""

    def __init__(self, size: int, fill: tuple[int, int, int] = DEFAULT_FILL):
        self.size, self.fill = size, tuple(fill)

    def __call__(self, img: Image.Image) -> Image.Image:
        return letterbox(img, self.size, self.fill)


def build_transforms(img_size: int, mean, std, fill: tuple[int, int, int] = DEFAULT_FILL):
    """The one transform used for every split, variant and model: resize, pad, normalise.

    There is no random operation (Phase 3 decision, 2026-12-06): any augmentation is done
    offline on the train split (`ml/tools/augment.py`) so that its effect can be measured alone.
    """
    return T.Compose([Letterbox(img_size, fill), T.ToTensor(), T.Normalize(mean, std)])


def balanced_sampler(
    labels: list[int], generator: torch.Generator | None = None
) -> WeightedRandomSampler:
    """Sample each class equally often, regardless of how many images it has."""
    counts = Counter(labels)
    weights = torch.tensor([1.0 / counts[y] for y in labels], dtype=torch.double)
    return WeightedRandomSampler(weights, num_samples=len(labels), replacement=True,
                                 generator=generator)


# ---- fixed split and data variants ------------------------------------------------------

SPLIT_NAMES = ("train", "val", "test", "unknown")
DROPPED = "dropped_leak"
"""Split label of a val/test image removed because a train image is a near copy of it."""
EVAL_NAMES = (*SPLIT_NAMES, "leak")
"""Frames `load_split` can return; "leak" holds the `dropped_leak` images (sensitivity check only,
never used for training, validation, tuning or the main test numbers)."""
VARIANTS = ("orig", "raw", "pre", "aug")


def file_sha256(path: str | Path) -> str:
    """sha256 of a file's bytes (stored in every run's config for traceability)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_split(df: pd.DataFrame, classes: list[str] | None = None) -> None:
    """Assert the invariants of a fixed split frame; raises ValueError on the first violation.

    No group and no path in two splits; `unknown_test` images only in `unknown`; every species
    of val/test (and, if `classes` is given, every class) present in train, val and test.

    A leave-one-dataset-out file (column `protocol` = "lodo") is the one exception to the last
    rule: the held-out source has only some of the species. There val and test must be non-empty
    and hold only train species, and no source may be in both test and train/val.
    """
    if df["path"].duplicated().any():
        raise ValueError("a path appears more than once in the split file")
    by_group = df.groupby("group")["split"].nunique()
    if (by_group > 1).any():
        raise ValueError(f"{int((by_group > 1).sum())} groups appear in more than one split")
    unknown = df["split"] == "unknown"
    role = df["role"] if "role" in df.columns else pd.Series("class", index=df.index)
    if (role[unknown] != "unknown_test").any() or (role[~unknown] == "unknown_test").any():
        raise ValueError("unknown_test images must be in the unknown split, and only those")
    known = df[~unknown]
    per = {n: set(known[known["split"] == n]["species"]) for n in ("train", "val", "test")}
    want = set(classes) if classes is not None else per["train"]
    lodo = "protocol" in df.columns and bool((df["protocol"] == "lodo").all())
    if lodo:
        empty = [n for n, have in per.items() if not have]
        if empty:
            raise ValueError(f"empty splits: {empty}")
        used = set(known.loc[known["split"] != "test", "source"])
        both = used & set(known.loc[known["split"] == "test", "source"])
        if both:
            raise ValueError(f"held-out source also in train/val: {sorted(both)}")
    for n, have in per.items():
        if want - have and not (lodo and n != "train"):
            raise ValueError(f"classes missing from {n}: {sorted(want - have)}")
        if have - want:
            raise ValueError(f"classes in {n} that are not in train: {sorted(have - want)}")


def load_split(path: str | Path, names: tuple[str, ...] = EVAL_NAMES) -> dict[str, pd.DataFrame]:
    """Read and validate the fixed split file (`path, species, source, group, role, split`).

    The whole file is validated (`check_split`), but only the frames named in `names` are
    returned: tuning passes ``("train", "val")`` and never receives test or unknown images.
    The result has the same keys as `make_splits`, with empty frames for the others.
    """
    df = pd.read_csv(path)
    missing = {"path", "species", "source", "group", "split"} - set(df.columns)
    if missing:
        raise ValueError(f"Split file is missing columns: {sorted(missing)}")
    bad = set(df["split"]) - set(SPLIT_NAMES) - {DROPPED}
    if bad:
        raise ValueError(f"Unknown split names in {path}: {sorted(bad)}")
    if "role" not in df.columns:
        df["role"] = df["split"].map(lambda x: "unknown_test" if x == "unknown" else "class")
    dropped = df[df["split"] == DROPPED]
    if len(dropped):
        _check_dropped(df, dropped)
    df = df[df["split"] != DROPPED]
    check_split(df)
    out = {k: (df[df["split"] == k].reset_index(drop=True) if k in names else df.iloc[0:0])
           for k in SPLIT_NAMES}
    out["leak"] = dropped.reset_index(drop=True) if "leak" in names else dropped.iloc[0:0]
    out["dropped"] = df.iloc[0:0]
    return out


def _check_dropped(df: pd.DataFrame, dropped: pd.DataFrame) -> None:
    """Dropped images must say which split they left (`orig_split` val/test) and must not share
    a group with any train image."""
    if "orig_split" not in df.columns or not dropped["orig_split"].isin(["val", "test"]).all():
        raise ValueError(f"{DROPPED} rows need orig_split = val or test")
    full = df["orig_split"].where(df["split"] == DROPPED, df["split"])
    by_group = full.groupby(df["group"]).nunique()
    if (by_group > 1).any():
        raise ValueError(f"{int((by_group > 1).sum())} groups span several splits "
                         f"(counting {DROPPED} images in their original split)")


def _variant_map(path: str | Path, name: str) -> dict[str, str]:
    """`src_path -> processed path` from a variant manifest (columns `src_path`, `path`)."""
    if not Path(path).exists():
        raise FileNotFoundError(
            f"{name} manifest not found: {path}. Run the preprocessing step first "
            f"(Phase 3.3) or use variant='orig' for development."
        )
    m = pd.read_csv(path)
    if not {"src_path", "path"} <= set(m.columns):
        raise ValueError(f"{path} needs columns src_path and path")
    return dict(zip(m["src_path"], m["path"], strict=True))


def _remap(df: pd.DataFrame, mapping: dict[str, str], name: str) -> pd.DataFrame:
    missing = [p for p in df["path"] if p not in mapping]
    if missing:
        raise ValueError(f"{len(missing)} images are missing from the {name} manifest, "
                         f"e.g. {missing[0]}")
    out = df.copy()
    out["src_path"] = out["path"]
    out["path"] = out["path"].map(mapping)
    return out


def _check_aug_is_current(cfg) -> None:
    """Reject an augmented set made from another split or preprocessed manifest.

    Uses the hashes in `augmented_meta.json` next to the augmented manifest, if it is there.
    A stale set would pair new originals with copies of old pixels, only in the classes that
    have copies.
    """
    meta_file = Path(cfg.aug_manifest).with_name("augmented_meta.json")
    if not meta_file.exists():
        return
    meta = json.loads(meta_file.read_text(encoding="utf-8"))
    used = {"preprocessed_manifest_sha256": cfg.pre_manifest,
            "split_sha256": getattr(cfg, "split", None)}
    for key, file in used.items():
        if file and hashlib.sha256(Path(file).read_bytes()).hexdigest() != meta[key]:
            raise ValueError(f"the augmented set is stale: {file} changed after it was made")


def resolve_variant(splits: dict[str, pd.DataFrame], cfg) -> dict[str, pd.DataFrame]:
    """Point each split at the files of the chosen data variant.

    - ``orig``: the original raw files, letterboxed on the fly (development and tests only).
    - ``raw``: EXIF-oriented originals letterboxed to 512 (`raw512` manifest).
    - ``pre``: preprocessed images (background removed, enhanced, 512), all splits.
    - ``aug``: train = the balanced augmented set; val, test and unknown = ``pre``.

    The ``aug`` manifest needs `path, species, source, group, src_path` (`src_path` = the raw
    path of the parent image). It is rejected at load time unless every parent is a train
    image and species, source and group equal the parent's, and no path collides with a
    val/test/unknown image; the tests check the same.
    """
    if cfg.variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}, got {cfg.variant!r}")
    if cfg.variant == "orig":
        return splits
    base = "raw" if cfg.variant == "raw" else "pre"
    mapping = _variant_map(cfg.raw_manifest if base == "raw" else cfg.pre_manifest, base)
    out = {k: (_remap(v, mapping, base) if len(v) else v) for k, v in splits.items()}
    if cfg.variant != "aug":
        return out
    _check_aug_is_current(cfg)

    aug = pd.read_csv(cfg.aug_manifest)
    need = {"path", "species", "source", "group", "src_path"}
    if not need <= set(aug.columns):
        raise ValueError(f"{cfg.aug_manifest} is missing columns {sorted(need - set(aug.columns))}")
    parents = splits["train"].set_index("path")
    if not aug["src_path"].isin(parents.index).all():
        bad = aug[~aug["src_path"].isin(parents.index)]
        raise ValueError(f"{len(bad)} augmented images have a parent that is not a train image, "
                         f"e.g. {bad['path'].iloc[0]}")
    par = parents.loc[aug["src_path"]]
    for col in ("group", "species", "source"):
        if (par[col].to_numpy() != aug[col].to_numpy()).any():
            raise ValueError(f"augmented images whose {col} differs from their parent's")
    if "kind" in aug.columns:
        own = aug[aug["kind"] == "original"]
        if (own["src_path"].map(mapping) != own["path"]).any():
            raise ValueError("the augmented set was not made from this preprocessed manifest")
    other = set().union(*(set(out[k]["path"]) for k in ("val", "test", "unknown", "leak")
                          if k in out))
    if aug["path"].isin(other).any():
        raise ValueError("an augmented image path collides with a val/test/unknown path")
    out["train"] = aug.reset_index(drop=True)
    return out

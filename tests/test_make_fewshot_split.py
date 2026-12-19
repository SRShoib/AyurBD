"""Tests for the few-shot splits (synthetic split file)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from ayurleaf.config import Config
from ayurleaf.data import load_split, resolve_variant
from ml.tools import make_fewshot_split as fs

SPECIES = ("a", "b", "c")


def parent() -> pd.DataFrame:
    """Per species: 24 train images in 12 groups over 2 sources, 2 val, 2 test; one unknown."""
    rows = []
    for s in SPECIES:
        for i in range(24):
            rows.append((f"raw/{s}/t{i:02d}.jpg", s, f"src{i // 2 % 2}", f"{s}-g{i // 2}",
                         "class", "train"))
        for split in ("val", "test"):
            rows += [(f"raw/{s}/{split}{i}.jpg", s, "src0", f"{s}-{split}{i}", "class", split)
                     for i in range(2)]
    rows.append(("raw/u/1.jpg", "u", "src0", "u1", "unknown_test", "unknown"))
    return pd.DataFrame(rows, columns=["path", "species", "source", "group", "role", "split"])


def pre_of(df: pd.DataFrame) -> dict[str, str]:
    return {p: p.replace("raw/", "pre/") for p in df["path"]}


def train_of(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["split"] == "train"]


def test_k_images_per_species_from_different_groups_and_both_sources():
    out = fs.fewshot_split(parent(), 5)
    for _, g in train_of(out).groupby("species"):
        assert len(g) == 5
        assert g["group"].nunique() == 5
        assert g["source"].nunique() == 2


def test_everything_but_train_is_unchanged():
    df = parent()
    out = fs.fewshot_split(df, 5)
    rest = df[df["split"] != "train"].sort_values("path").reset_index(drop=True)
    pd.testing.assert_frame_equal(
        out[out["split"] != "train"].sort_values("path").reset_index(drop=True), rest)


def test_five_shots_are_inside_ten_and_the_choice_is_fixed():
    five, ten = (set(train_of(fs.fewshot_split(parent(), k))["path"]) for k in (5, 10))
    assert five < ten
    assert set(train_of(fs.fewshot_split(parent(), 5))["path"]) == five


def test_too_few_images_is_an_error():
    with pytest.raises(ValueError, match="fewer than 30"):
        fs.fewshot_split(parent(), 30)


def test_repeats_hold_only_the_chosen_images_and_load_as_the_aug_variant(tmp_path: Path):
    df = parent()
    frame = fs.fewshot_split(df, 5)
    manifest = fs.repeated_manifest(frame, pre_of(df), 20)
    assert manifest.groupby("species").size().tolist() == [20, 20, 20]
    assert set(manifest["src_path"]) == set(train_of(frame)["path"])
    assert (manifest.groupby("src_path").size() == 4).all()

    pre_file = tmp_path / "pre.csv"
    listing = pd.DataFrame(list(pre_of(df).items()), columns=["src_path", "path"])
    listing.to_csv(pre_file, index=False)
    fs.write(tmp_path / "k5", frame, manifest, {"k": 5}, str(pre_file))
    cfg = Config(split=str(tmp_path / "k5" / "split.csv"), variant="aug",
                 pre_manifest=str(pre_file),
                 aug_manifest=str(tmp_path / "k5" / "augmented_manifest.csv"))
    splits = resolve_variant(load_split(cfg.split, ("train", "val", "test", "unknown")), cfg)
    assert len(splits["train"]) == 60
    assert (len(splits["val"]), len(splits["test"]), len(splits["unknown"])) == (6, 6, 1)


def test_an_existing_split_is_not_overwritten_with_other_content(tmp_path: Path):
    df = parent()
    pre_file = tmp_path / "pre.csv"
    pre_file.write_text("src_path,path\n", encoding="utf-8")
    for k in (5, 5):                                    # the same content again is fine
        frame = fs.fewshot_split(df, k)
        fs.write(tmp_path / "out", frame, fs.repeated_manifest(frame, pre_of(df), 20), {},
                 str(pre_file))
    with pytest.raises(FileExistsError):               # same split, other number of repeats
        fs.write(tmp_path / "out", frame, fs.repeated_manifest(frame, pre_of(df), 40), {},
                 str(pre_file))
    other = fs.fewshot_split(df, 10)
    with pytest.raises(FileExistsError):
        fs.write(tmp_path / "out", other, fs.repeated_manifest(other, pre_of(df), 20), {},
                 str(pre_file))

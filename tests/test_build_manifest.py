"""Tests for ml/tools/build_manifest.py on small synthetic datasets (no real data needed)."""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ml.tools import build_manifest as bm
from tests.conftest import save, smooth_image, write_config

RAW = "data/raw/"


def run(tree: Path, workers: int = 1) -> pd.DataFrame:
    return bm.build_manifest(tree / "datasets.yaml", tree, workers=workers)


def read(tree: Path, name: str) -> pd.DataFrame:
    return pd.read_csv(tree / "data/processed" / name, keep_default_na=False)


def test_manifest_columns_and_rows(tree: Path) -> None:
    run(tree)
    m = read(tree, "manifest.csv")
    assert list(m.columns) == bm.MANIFEST_COLUMNS
    assert len(m) == 10  # 11 image files, 1 broken
    assert m.path.is_monotonic_increasing
    assert all(p.startswith(RAW) and "\\" not in p for p in m.path)
    assert set(m.species) == {"Species one", "Species two", "Genus sp."}
    pooled = m[m.source == "DsB"]
    assert set(pooled.raw_label) == {"One", "Odd"}  # Train/Test pooled, label = parent folder
    assert set(m[m.species == "Genus sp."].role) == {"unknown_test"}


def test_broken_and_non_image_files_are_skipped(tree: Path) -> None:
    run(tree)
    m, s = read(tree, "manifest.csv"), read(tree, "skipped.csv")
    assert set(s.path) == {RAW + "DsB/Test/One/broken.jpg", RAW + "DsB/notes.txt"}
    assert all(s.reason.str.len() > 0)
    assert not set(s.path) & set(m.path)


def test_near_duplicates_share_a_group_within_and_across_sources(tree: Path) -> None:
    run(tree)
    g = read(tree, "manifest.csv").set_index("path").group
    assert g[RAW + "DsA/Leaf One/a1.jpg"] == g[RAW + "DsA/Leaf One/a1_small.jpg"]
    assert g[RAW + "DsA/Leaf One/a2.jpg"] == g[RAW + "DsB/Train/One/c1.JPG"]
    # group id is the smallest path in the component
    assert g[RAW + "DsB/Train/One/c1.JPG"] == RAW + "DsA/Leaf One/a2.jpg"


def test_cross_species_pairs_are_listed_but_not_merged(tree: Path) -> None:
    run(tree)
    g = read(tree, "manifest.csv").set_index("path").group
    assert g[RAW + "DsA/Leaf One/a3.jpg"] != g[RAW + "DsA/Leaf Two/b3.jpg"]
    d = read(tree, "duplicates.csv")
    cross = d[d.cross_species.astype(str) == "True"]
    assert len(cross) == 1 and cross.merged.astype(str).tolist() == ["False"]
    assert set(d[d.cross_species.astype(str) == "False"].merged.astype(str)) == {"True"}


def test_cross_species_pairs_merge_when_allowed(tree: Path) -> None:
    write_config(tree, merge_across_species=True)
    run(tree)
    g = read(tree, "manifest.csv").set_index("path").group
    assert g[RAW + "DsA/Leaf One/a3.jpg"] == g[RAW + "DsA/Leaf Two/b3.jpg"]


def test_unrelated_images_are_not_grouped(tree: Path) -> None:
    run(tree)
    m = read(tree, "manifest.csv")
    assert m.group.nunique() == len(m) - 2  # exactly the two same-species pairs merge
    d = read(tree, "duplicates.csv")
    assert len(d) == 3 and d.cross_source.astype(str).eq("True").sum() == 1


def test_unmapped_folder_raises_with_its_name(tree: Path) -> None:
    save(smooth_image(9), tree / "data/raw/DsA/Mystery/x.jpg")
    with pytest.raises(bm.LabelMapError, match="DsA/Mystery"):
        run(tree)


@pytest.mark.parametrize(
    ("row", "message"),
    [
        ("DsA,Leaf One,,class,", "blank scientific_name"),
        ("DsA,Leaf One,Species one,class,TO VERIFY later", "to verify"),
        ("DsA,Leaf One,Species one,train,", "role"),
    ],
)
def test_label_map_refuses_incomplete_rows(tree: Path, row: str, message: str) -> None:
    lm = tree / "data/label_map.csv"
    lines = lm.read_text(encoding="utf-8").splitlines()
    lines[1] = row
    lm.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(bm.LabelMapError, match=message):
        run(tree)


def test_output_is_deterministic(tree: Path) -> None:
    out = tree / "data/processed"
    run(tree, workers=1)
    first = {n: (out / n).read_bytes() for n in ("manifest.csv", "duplicates.csv", "skipped.csv")}
    (out / "phash.csv").unlink()
    run(tree, workers=2)  # fresh hashes, through the process pool
    assert {n: (out / n).read_bytes() for n in first} == first
    run(tree, workers=1)  # cached hashes
    assert {n: (out / n).read_bytes() for n in first} == first


def test_assign_groups_does_not_depend_on_pair_order() -> None:
    paths = [f"p{i:02d}" for i in range(12)]
    pairs = [(0, 5, 1), (5, 9, 2), (3, 4, 0), (7, 11, 6), (9, 10, 3)]
    expected = bm.assign_groups(paths, pairs)
    rng = random.Random(0)
    for _ in range(20):
        shuffled = pairs[:]
        rng.shuffle(shuffled)
        assert bm.assign_groups(paths, shuffled) == expected
    assert expected[10] == "p00" and expected[11] == "p07" and expected[4] == "p03"


def test_near_duplicate_pairs_matches_brute_force() -> None:
    rng = np.random.default_rng(0)
    base = rng.integers(0, 2**63, size=40, dtype=np.uint64)
    flips = np.uint64(1) << rng.integers(0, 64, size=40).astype(np.uint64)
    hashes = np.concatenate([base, base ^ flips])  # every base hash has a 1-bit neighbour
    got = bm.near_duplicate_pairs(hashes, 6, chunk=7)
    want = [
        (i, j, bin(int(hashes[i]) ^ int(hashes[j])).count("1"))
        for i in range(len(hashes)) for j in range(i + 1, len(hashes))
        if bin(int(hashes[i]) ^ int(hashes[j])).count("1") <= 6
    ]
    assert got == want and len(got) >= 40


@pytest.mark.parametrize(
    ("name", "flag"),
    [
        ("leaf_aug_3.jpg", True), ("IMG_flip.jpg", True), ("x_rotated90.jpg", True),
        ("rot_15.jpg", True), ("img-bright.png", True), ("neem_12.jpg", False),
        ("Terminalia arjuna (Arjun) (1).JPG", False), ("carrot_1.jpg", False),
    ],
)
def test_looks_augmented(name: str, flag: bool) -> None:
    assert bm.looks_augmented(f"data/raw/x/{name}") is flag

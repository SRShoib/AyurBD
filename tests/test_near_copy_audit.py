"""Near-copy audit: dihedral variants, neighbour search, threshold effect, review pages."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from ml.tools import near_copy_audit as nc
from ml.tools.review_cross_pairs import render


def unit(a: np.ndarray) -> np.ndarray:
    return a / np.linalg.norm(a, axis=-1, keepdims=True)


def test_dihedral_variants_are_the_eight_distinct_flips_and_rotations() -> None:
    x = torch.arange(2 * 3 * 4 * 4, dtype=torch.float32).reshape(2, 3, 4, 4)
    v = [nc.dihedral(x, t) for t in range(8)]
    assert torch.equal(v[0], x) and torch.equal(v[2], torch.rot90(x, 2, dims=[2, 3]))
    assert torch.equal(v[4], torch.flip(x, dims=[3]))
    flat = {tuple(t.flatten().tolist()) for t in v}
    assert len(flat) == 8


def make_emb(n=6, d=16, seed=0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    g = unit(rng.normal(size=(n, d)))
    emb = np.stack([g] * 8)                      # variants of an image: same vector by default
    return emb


def test_find_pairs_detects_a_flipped_copy_through_the_best_variant() -> None:
    emb = make_emb()
    rng = np.random.default_rng(1)
    # image 3 is a mirrored copy of image 1: variant 4 of image 3 equals image 1's embedding
    emb[0, 3] = unit(emb[0, 1] + 0.02 * rng.normal(size=16))
    emb[4, 3] = emb[0, 1]
    pairs = nc.find_pairs(emb, k=3, min_sim=0.9)
    row = pairs[(pairs.i == 1) & (pairs.j == 3)]
    assert len(row) == 1 and row["sim"].iloc[0] == pytest.approx(1.0, abs=1e-4)
    assert row["transform"].iloc[0] == "flipH"
    assert (pairs.i < pairs.j).all() and not pairs.duplicated(["i", "j"]).any()


def test_find_pairs_never_pairs_an_image_with_itself_and_respects_min_sim() -> None:
    pairs = nc.find_pairs(make_emb(), k=5, min_sim=0.99)
    assert len(pairs) == 0


def manifest() -> pd.DataFrame:
    rows = [("a1.png", "A a", "S1", "g1"), ("a2.png", "A a", "S2", "g2"),
            ("a3.png", "A a", "S2", "g3"), ("b1.png", "B b", "S1", "g4"),
            ("b2.png", "B b", "S1", "g5")]
    return pd.DataFrame(rows, columns=["path", "species", "source", "group"])


def test_annotate_flags_species_and_group() -> None:
    pairs = pd.DataFrame({"i": [0, 0, 3], "j": [1, 3, 4], "sim": [0.97, 0.9, 0.85],
                          "transform": ["id", "rot90", "id"]})
    out = nc.annotate(pairs, manifest())
    assert list(out["same_species"]) == [True, False, True]
    assert not out["same_group"].any() and list(out["distance"]) == [0.97, 0.9, 0.85]


def test_merged_group_stats_chain_and_counts() -> None:
    links = pd.DataFrame({"path_a": ["a1.png", "a2.png"], "path_b": ["a2.png", "a3.png"]})
    st = nc.merged_group_stats(manifest(), links)
    assert st["groups_merged"] == 2 and st["images_in_merged_groups"] == 2
    assert st["largest_group"] == 3 and st["largest_species"] == "A a"
    assert st["largest_share"] == pytest.approx(1.0) and st["classes_over_10pct"] == 2
    none = nc.merged_group_stats(manifest(), pd.DataFrame({"path_a": [], "path_b": []}))
    assert none["groups_merged"] == 0 and none["largest_group"] == 1


def test_threshold_page_and_cosine_review_page(tmp_path) -> None:
    m = manifest()
    for p in m["path"]:
        Image.new("RGB", (20, 20), "green").save(tmp_path / p)
    pairs = nc.annotate(pd.DataFrame({
        "i": [0, 0, 3], "j": [1, 3, 4], "sim": [0.97, 0.91, 0.85],
        "transform": ["id", "rot90", "id"]}), m)
    page = nc.threshold_page(pairs, m, tmp_path, per_bin=2)
    assert "Effect of each threshold" in page and "rot90" in page and "same species" in page
    cross = pairs[~pairs["same_species"]].reset_index(drop=True)
    html = render(cross, tmp_path, 0.9, metric="cosine")
    assert "near_copy_cross_decisions.csv" in html and "cross_pair_review_cosine_v1_" in html
    assert "DINOv2 similarity 0.910" in html
    old = render(cross.assign(distance=2), tmp_path, 2)      # the phash page keeps its old key
    assert 'const KEY="cross_pair_review_v1_"' in old and "cross_pair_decisions.csv" in old


def test_average_linkage_merges_a_burst_but_not_a_chain() -> None:
    rng = np.random.default_rng(0)
    d = 32
    base = unit(rng.normal(size=d))
    other = unit(rng.normal(size=d))
    # images 0,1,2: a tight burst; image 3 is only close to 2 (a chain end); 4,5: other leaf
    v = [base, unit(base + 0.02 * rng.normal(size=d)), unit(base + 0.02 * rng.normal(size=d)),
         unit(0.55 * base + 0.45 * other), other, unit(other + 0.02 * rng.normal(size=d))]
    g = np.stack(v).astype(np.float32)
    emb = np.stack([g] * 8)
    m = pd.DataFrame({"path": [f"i{k}.png" for k in range(6)], "species": ["A a"] * 6,
                      "source": ["S"] * 6, "group": [f"g{k}" for k in range(6)]})
    lk = nc.species_linkages(emb, m)
    links = nc.average_links(lk, m, threshold=0.95)
    comp = nc.merged_group_stats(m, links)
    assert comp["largest_group"] == 3                       # the burst 0,1,2 only
    assert {"i3.png"}.isdisjoint(set(links["path_a"]) | set(links["path_b"]))
    loose = nc.average_links(lk, m, threshold=-0.5)       # everything is within 1.5
    assert nc.merged_group_stats(m, loose)["largest_group"] == 6

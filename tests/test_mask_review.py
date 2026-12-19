"""Mask review: sampling, the three settings and the page."""
from __future__ import annotations

import numpy as np
import pandas as pd
from PIL import Image

from ayurleaf.preprocess import PreprocessConfig
from ml.tools.mask_review import (
    apply_rules,
    branch_examples,
    build_sample,
    cached_mask,
    render,
    review_sections,
    summary_markdown,
    variants,
)

CFG = PreprocessConfig(size=64, max_side=128)


def two_leaves() -> Image.Image:
    arr = np.full((100, 100, 3), 232, np.uint8)
    arr[20:80, 20:50] = (40, 140, 50)
    arr[20:80, 70:80] = (40, 140, 50)            # 25 % of the green, not connected
    return Image.fromarray(arr)


def upper_half(img: Image.Image) -> np.ndarray:
    alpha = np.zeros((img.height, img.width), np.uint8)
    alpha[20:50, 20:50] = 255
    return alpha


def make_row(path="a.png", species="A b", source="S") -> dict:
    img = two_leaves()
    return {"path": path, "species": species, "source": source, "in_compare": True,
            "in_random": True, **apply_rules(img, upper_half(img), CFG)}


def test_variants() -> None:
    v = variants(CFG)
    assert v["combined"] == CFG
    assert (v["previous"].min_coverage, v["previous"].min_largest_component) == (0.05, 0.6)
    assert v["two_rules"].mask_mode == "repair" and v["two_rules"].min_coverage == CFG.min_coverage


def test_only_the_combined_mask_recovers_an_unconnected_leaf() -> None:
    row = make_row()
    assert row["two_rules_status"] == "fallback" and row["two_rules_reason"] == "green_lost"
    assert row["combined_status"] == "ok" and row["combined_kept"] > 0.99
    assert row["u2net_kept"] < 0.4 and row["added_green_share"] > 0.14
    text = summary_markdown(pd.DataFrame([row]), CFG)
    assert "| S | 1 | 1 | 1 | 0 |" in text and "| A b | 1 | 1 | 1 | 0 |" in text


def test_sample_takes_random_train_images_and_keeps_the_compare_sample() -> None:
    rows = [{"species": s, "source": "D", "split": sp}
            for s in ("a", "b") for sp, n in (("train", 30), ("test", 5)) for _ in range(n)]
    for i, r in enumerate(rows):
        r["path"] = f"{i}.jpg"
    rows.append({"path": "unk.jpg", "species": "u", "source": "D", "split": "unknown"})
    split = pd.DataFrame(rows)
    out = build_sample(split, split, per_class_random=20, seed=1)
    train = set(split[split["split"] == "train"]["path"])
    assert set(out["path"]) <= train | {"unk.jpg"} and out["path"].is_unique
    assert "unk.jpg" not in set(out[out["in_random"]]["path"])   # random part: train only
    assert int(out["in_random"].sum()) == 40 and int(out["in_compare"].sum()) == 7


def test_branch_examples_take_one_per_species_then_the_worst() -> None:
    rows = pd.DataFrame(
        [{"source": "BDMedicinalPlant", "species": s, "u2net_kept": k, "path": f"{s}{k}"}
         for s, k in [("Ocimum tenuiflorum", 0.1), ("Ocimum tenuiflorum", 0.2),
                      ("Terminalia chebula", 0.5), ("Cymbopogon citratus", 0.6),
                      ("Azadirachta indica", 0.7), ("Mesua ferrea", 0.0)]]
        + [{"source": "Other", "species": "Azadirachta indica", "u2net_kept": 0.0, "path": "x"}])
    got = branch_examples(rows)
    assert got["u2net_kept"].tolist() == [0.1, 0.5, 0.6, 0.7, 0.2]


def test_review_page_has_three_columns_and_reuses_cached_masks(tmp_path) -> None:
    two_leaves().save(tmp_path / "a.png")
    calls = []

    def mask(img: Image.Image) -> np.ndarray:
        calls.append(1)
        return upper_half(img)

    sections = review_sections(pd.DataFrame([make_row()]), CFG, n=30)
    assert [len(f) for f in sections.values()] == [1, 0, 1, 0]
    cached_mask(two_leaves(), "a.png", tmp_path / "masks", mask)
    page = render(sections, CFG, tmp_path, tmp_path / "masks", mask)
    assert len(calls) == 1 and "<th>combined mask</th>" in page
    assert page.count("<img ") == 3 * 2


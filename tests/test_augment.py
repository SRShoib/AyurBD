"""Augmentation: the plan, the balanced train set and the leakage rules."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from ayurleaf.data import file_sha256, load_split, resolve_variant
from ayurleaf.preprocess import PreprocessConfig
from ml.tools.augment import (
    TECHNIQUES,
    AugmentConfig,
    augment_image,
    class_counts,
    copies_per_original,
    generate,
    main,
    plan_table,
    sample_grid,
    select_originals,
    to_markdown,
)

FILL = PreprocessConfig().fill
CFG = AugmentConfig(target=8)


def split_frame() -> pd.DataFrame:
    rows = []
    for species, n_train in (("a", 12), ("b", 3)):
        for split, n in (("train", n_train), ("val", 2), ("test", 2)):
            for i in range(n):
                rows.append({"path": f"{species}/{split}/{i}.jpg", "species": species,
                             "source": f"S{i % 2}", "group": f"{species}-{split}-{i // 2}",
                             "role": "class", "split": split})
    rows.append({"path": "u/0.jpg", "species": "u", "source": "S0", "group": "u",
                 "role": "unknown_test", "split": "unknown"})
    return pd.DataFrame(rows)


def test_plan_counts_reach_the_target_by_adding_or_dropping() -> None:
    train = split_frame().query("split == 'train'")
    counts = class_counts(train)
    assert counts.loc["a"].to_dict() == {"originals": 12, "groups": 6, "sources": 2}
    t = plan_table(counts, [6]).set_index("species")
    assert t.loc["a", ["kept", "generated", "dropped"]].tolist() == [6, 0, 6]
    assert t.loc["b", ["kept", "generated", "dropped"]].tolist() == [3, 3, 0]
    assert t.loc["b", "per_original"] == 1.0
    assert ((t["kept"] + t["generated"]) == 6).all()
    with pytest.raises(ValueError, match="positive"):
        plan_table(counts, [0])


def test_markdown_has_one_row_per_class_and_the_totals() -> None:
    text = to_markdown(plan_table(class_counts(split_frame().query("split == 'train'")), [6, 24]))
    assert "| a | 12 | 6 | 2 | drop 6 | +12 (1.0x) |" in text
    assert "| b | 3 | 2 | 2 | +3 (1.0x) | +21 (7.0x) |" in text
    assert "| **originals kept** | 15 |  |  | 9 | 15 |" in text
    assert "| **train set size** |  |  |  | 12 | 48 |" in text


def test_command_counts_train_rows_only(tmp_path) -> None:
    split_frame().to_csv(tmp_path / "split.csv", index=False)
    main(["plan", "--split", str(tmp_path / "split.csv"), "--targets", "10",
          "--out", str(tmp_path / "plan.md")])
    table = pd.read_csv(tmp_path / "plan.csv")
    assert table["originals"].tolist() == [12, 3]            # no val, test or unknown rows
    assert (tmp_path / "plan.md").exists() and not list(tmp_path.rglob("*.jpg"))


def test_downsampling_uses_every_group_once_first_and_lets_sources_take_turns() -> None:
    rows = [{"path": f"big/{g}/{i}", "group": f"g{g}", "source": "S0"}
            for g in range(10) for i in range(20)]
    rows += [{"path": f"small/{i}", "group": f"h{i}", "source": "S1"} for i in range(10)]
    g = pd.DataFrame(rows)
    kept = select_originals(g, 20, 1)
    assert len(kept) == 20 and kept["group"].nunique() == 20        # every group exactly once
    kept = select_originals(g, 12, 1)
    assert kept["source"].value_counts().to_dict() == {"S0": 6, "S1": 6}
    assert select_originals(g, 12, 1)["path"].tolist() == kept["path"].tolist()
    assert select_originals(g, 500, 1)["path"].tolist() == sorted(g["path"])


def test_copies_are_spread_evenly() -> None:
    counts = copies_per_original(48, 952, 3)
    assert counts.sum() == 952 and set(counts) == {19, 20}
    assert copies_per_original(5, 0, 3).tolist() == [0] * 5


def _leaf_image() -> Image.Image:
    arr = np.full((128, 128, 3), FILL, np.uint8)
    arr[30:100, 50:80] = (40, 140, 50)
    arr[40:60, 55:65] = (90, 180, 60)
    return Image.fromarray(arr)


def test_a_copy_is_deterministic_uses_2_or_3_techniques_and_keeps_the_background() -> None:
    img, seen = _leaf_image(), set()
    for seed in range(60):
        out, used = augment_image(img, CFG, FILL, seed)
        seen |= set(used)
        assert out.size == img.size and 2 <= len(used) <= 3
        assert tuple(np.asarray(out)[1, 1]) == FILL                  # flat background unchanged
        assert np.array_equal(np.asarray(out), np.asarray(augment_image(img, CFG, FILL, seed)[0]))
    assert seen == set(TECHNIQUES)


def test_fallback_images_are_kept_but_never_copied(tmp_path) -> None:
    _project(tmp_path)
    pre = pd.read_csv(tmp_path / "data/processed/preprocessed_manifest.csv")
    train = load_split(tmp_path / "split.csv", names=("train",))["train"]
    paths = dict(zip(pre["src_path"], pre["path"], strict=True))
    bad = train.loc[train["species"] == "small", "path"].iloc[0]
    m = generate(train, paths, CFG, FILL, tmp_path, "data/processed", no_copies=frozenset([bad]))
    small = m[m["species"] == "small"]
    assert len(small) == 8 and (small["src_path"] == bad).sum() == 1      # the original only
    assert small[small["kind"] == "generated"]["src_path"].value_counts().tolist() == [3, 2]
    with pytest.raises(ValueError, match="may be copied"):
        generate(train, paths, CFG, FILL, tmp_path, "data/processed",
                 no_copies=frozenset(train["path"]))


def test_leaf_pixels_on_the_frame_are_not_painted_as_background() -> None:
    arr = np.full((64, 64, 3), FILL, np.uint8)
    arr[20:44, 0:40] = (40, 140, 50)                        # leaf running out of the left edge
    cfg = AugmentConfig(min_techniques=8, max_techniques=8, rotation_deg=0, shear_deg=0,
                        zoom_min=1.0, zoom_max=1.0, crop_shift=0.0, blur_min=0.0, blur_max=0.0)
    for seed in range(8):                                   # flips move the leaf to any side
        out = np.asarray(augment_image(Image.fromarray(arr), cfg, FILL, seed)[0], dtype=int)
        edge = np.concatenate([out[:, 0], out[:, -1]])
        assert (np.abs(edge - np.array(FILL)).max(axis=-1) > 20).sum() >= 22


def _project(tmp_path: Path) -> pd.DataFrame:
    """A split with a large and a small class, and the preprocessed image of every row."""
    rows, pre = [], []
    for species, n_train in (("big", 12), ("small", 3)):
        for split, n in (("train", n_train), ("val", 2), ("test", 2)):
            for i in range(n):
                raw = f"data/raw/S{i % 2}/{species}/{split}_{i}.jpg"
                out = f"data/processed/preprocessed/S{i % 2}/{species}/{split}_{i}.jpg"
                (tmp_path / out).parent.mkdir(parents=True, exist_ok=True)
                _leaf_image().save(tmp_path / out)
                rows.append({"path": raw, "species": species, "source": f"S{i % 2}",
                             "group": f"{species}-{split}-{i}", "role": "class", "split": split})
                pre.append({"src_path": raw, "path": out, "split": split})
    pd.DataFrame(pre).to_csv(tmp_path / "data/processed/preprocessed_manifest.csv", index=False)
    split = pd.DataFrame(rows)
    split.to_csv(tmp_path / "split.csv", index=False)
    return split


def test_generated_set_is_balanced_train_only_and_loads_for_training(tmp_path) -> None:
    split = _project(tmp_path)
    pre_csv = tmp_path / "data/processed/preprocessed_manifest.csv"
    pre = pd.read_csv(pre_csv)
    paths = dict(zip(pre["src_path"], pre["path"], strict=True))
    train = load_split(tmp_path / "split.csv", names=("train",))["train"]
    m = generate(train, paths, CFG, FILL, tmp_path, "data/processed")
    assert m.groupby("species").size().to_dict() == {"big": 8, "small": 8}
    assert set(m.query("species == 'big'")["kind"]) == {"original"}
    other = split[split["split"] != "train"]
    assert set(m["src_path"]) <= set(train["path"])
    assert not set(m["group"]) & set(other["group"])            # nothing from a val/test group
    made = m[m["kind"] == "generated"]
    assert len(made) == 5 and all((tmp_path / p).exists() for p in made["path"])
    assert made["techniques"].str.split(";").map(len).between(2, 3).all()
    again = generate(train, paths, CFG, FILL, tmp_path, "data/processed", workers=2)
    pd.testing.assert_frame_equal(m, again)

    m.to_csv(tmp_path / "aug.csv", index=False)
    cfg = SimpleNamespace(variant="aug", raw_manifest=None, pre_manifest=pre_csv,
                          aug_manifest=tmp_path / "aug.csv")
    out = resolve_variant(load_split(tmp_path / "split.csv"), cfg)
    assert len(out["train"]) == 16 and len(out["val"]) == 4
    meta = {"preprocessed_manifest_sha256": "0" * 64, "split_sha256": "0" * 64}
    (tmp_path / "augmented_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError, match="stale"):
        resolve_variant(load_split(tmp_path / "split.csv"), cfg)

    sample_grid(m, CFG, FILL, tmp_path, tmp_path / "grid", species=("big", "small"))
    assert (tmp_path / "grid/big.jpg").exists() and (tmp_path / "grid/index.html").exists()


def test_config_file_matches_the_defaults() -> None:
    assert AugmentConfig.from_yaml("ml/configs/augment.yaml") == AugmentConfig()


def test_real_augmented_set_has_nothing_from_val_or_test_groups() -> None:
    """The required leakage check on the real files (skipped before they exist)."""
    split_file = Path("data/processed/split.csv")
    manifest = Path("data/processed/augmented_manifest.csv")
    if not (split_file.exists() and manifest.exists()):
        pytest.skip("no augmented set generated yet")
    split, aug = pd.read_csv(split_file), pd.read_csv(manifest)
    train = split[split["split"] == "train"].set_index("path")
    held_out = split[split["split"] != "train"]                # val, test, unknown, dropped_leak
    assert not set(aug["group"]) & set(held_out["group"])
    assert not set(aug["src_path"]) & set(held_out["path"])
    assert set(aug["src_path"]) <= set(train.index)
    parents = train.loc[aug["src_path"]]
    for col in ("group", "species", "source"):
        assert (parents[col].to_numpy() == aug[col].to_numpy()).all(), col
    target = AugmentConfig.from_yaml("ml/configs/augment.yaml").target
    assert set(aug.groupby("species").size()) == {target}
    assert all(Path(p).exists() for p in aug["path"])
    pre = pd.read_csv("data/processed/preprocessed_manifest.csv")
    fallbacks = set(pre.loc[pre["status"] == "fallback", "src_path"])
    assert not set(aug.loc[aug["kind"] == "generated", "src_path"]) & fallbacks


def test_a_protocol_split_gets_its_own_set_and_cannot_replace_the_main_one(tmp_path) -> None:
    split = _project(tmp_path).assign(protocol="rotation")
    split.to_csv(tmp_path / "protocol.csv", index=False)
    pre_csv = tmp_path / "data/processed/preprocessed_manifest.csv"
    pd.read_csv(pre_csv).assign(status="ok").to_csv(pre_csv, index=False)
    (tmp_path / "augment.yaml").write_text("target: 8", encoding="utf-8")
    main_manifest = tmp_path / "data/processed/augmented_manifest.csv"
    main_manifest.write_text("kept", encoding="utf-8")
    args = ["generate", "--split", str(tmp_path / "protocol.csv"), "--root", str(tmp_path),
            "--config", str(tmp_path / "augment.yaml"), "--workers", "1"]
    with pytest.raises(SystemExit):
        main(args)
    assert main_manifest.read_text(encoding="utf-8") == "kept"
    main([*args, "--out-root", "proto", "--pre-root", "data/processed"])
    made = pd.read_csv(tmp_path / "proto/augmented_manifest.csv")
    new = made[made["kind"] == "generated"]["path"]
    assert len(new) == 5 and new.str.startswith("proto/augmented/").all()
    meta = json.loads((tmp_path / "proto/augmented_meta.json").read_text(encoding="utf-8"))
    assert meta["split_sha256"] == file_sha256(tmp_path / "protocol.csv")
    assert meta["preprocessed_manifest_sha256"] == file_sha256(pre_csv)

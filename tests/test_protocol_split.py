"""LODO and held-out-species splits derived from the fixed split."""
import json

import numpy as np
import pandas as pd
import pytest

from ayurleaf.data import check_split, load_split
from ml.tools.make_protocol_split import (
    add_similarity,
    build_all,
    lodo_split,
    main,
    rotation_species,
    rotation_split,
    similarity_counts,
)

CFG = {"lodo": {"sources": ["A", "B"]},
       "open_set_rotations": {"n_rotations": 2, "species_per_rotation": 1, "seed": 42}}
CLASSES = ["s1", "s2", "s3"]


def _rows(species, source, split, n, start=0, group=None):
    return [{"path": f"{source}/{species}/{split}{i}.jpg", "species": species, "source": source,
             "group": group or f"{source}-{species}-{split}{i}", "role": "class", "split": split,
             "orig_split": "test" if split == "dropped_leak" else split, "leak_sim": 0.5,
             "group_leak": False} for i in range(start, start + n)]


@pytest.fixture
def fixed() -> pd.DataFrame:
    """s1 and s2 are in both sources, s3 only in B."""
    rows = []
    for species, source in [("s1", "A"), ("s2", "A"), ("s1", "B"), ("s2", "B"), ("s3", "B")]:
        for split, n in (("train", 4), ("val", 2), ("test", 2)):
            rows += _rows(species, source, split, n)
    rows += _rows("s1", "A", "dropped_leak", 1)
    rows += _rows("s1", "B", "dropped_leak", 1)
    rows += _rows("s1", "A", "train", 1, start=9, group="span")   # one group, two sources
    rows += _rows("s1", "B", "train", 1, start=9, group="span")
    unknown = _rows("gus", "B", "unknown", 2)
    for r in unknown:
        r["role"] = "unknown_test"
    return pd.DataFrame(rows + unknown)


def test_lodo_split_holds_out_the_whole_source(fixed):
    out, info = lodo_split(fixed, "A")
    test, used = out[out["split"] == "test"], out[out["split"].isin(["train", "val"])]
    assert set(test["source"]) == {"A"} and set(used["source"]) == {"B"}
    assert len(test) == int((fixed["source"] == "A").sum())      # every split of the source
    assert not set(test["group"]) & set(used["group"])
    assert info["train_val_dropped_shared_group"] == 1
    assert not (out["split"] == "unknown").any()           # Gustavia is from B, not held out
    assert (lodo_split(fixed, "B")[0]["split"] == "unknown").sum() == 2
    assert "leak_sim" not in out.columns and (out["protocol"] == "lodo").all()


def test_lodo_split_skips_species_without_train_elsewhere(fixed):
    out, info = lodo_split(fixed, "B")
    assert "s3" not in set(out["species"])
    assert info["classes"] == 2 and info["test_species"] == ["s1", "s2"]
    assert info["held_images_of_species_without_train"] == 8
    with pytest.raises(ValueError, match="not in the split"):
        lodo_split(fixed, "C")


def test_lodo_frame_loads_although_test_lacks_classes(fixed, tmp_path):
    out, _ = lodo_split(fixed[~((fixed["source"] == "A") & (fixed["species"] == "s2"))], "A")
    assert set(out.loc[out["split"] == "test", "species"]) == {"s1"}
    out.to_csv(tmp_path / "split.csv", index=False)
    frames = load_split(tmp_path / "split.csv")
    assert len(frames["test"]) and not len(frames["leak"])
    # without the protocol mark the normal rule applies
    with pytest.raises(ValueError, match="classes missing from test"):
        check_split(out.drop(columns="protocol"))


def test_lodo_check_rejects_a_source_on_both_sides(fixed):
    out, _ = lodo_split(fixed, "A")
    bad = out.copy()
    bad.loc[bad.index[bad["split"] == "train"][0], "source"] = "A"
    with pytest.raises(ValueError, match="held-out source"):
        check_split(bad)
    with pytest.raises(ValueError, match="empty splits"):
        check_split(out[out["split"] != "val"])


def test_rotation_species_are_disjoint_and_reproducible():
    classes = [f"s{i:02d}" for i in range(30)]
    sets = rotation_species(classes, 3, 5, 42)
    assert [len(s) for s in sets] == [5, 5, 5] and len(set().union(*sets)) == 15
    assert sets == rotation_species(classes[::-1], 3, 5, 42)
    with pytest.raises(ValueError):
        rotation_species(classes[:5], 1, 5, 42)


def test_rotation_split_moves_the_species_to_unknown(fixed):
    out, info = rotation_split(fixed, ["s2"])
    unknown = out[out["split"] == "unknown"]
    assert set(unknown["species"]) == {"s2"} and (unknown["role"] == "unknown_test").all()
    assert len(unknown) == int((fixed["species"] == "s2").sum())
    rest = out[out["split"] != "unknown"]
    assert set(rest["species"]) == {"s1", "s3"} and "dropped_leak" not in set(rest["split"])
    assert "gus" not in set(out["species"]) and info["classes"] == 2
    assert "leak_sim" in out.columns
    with pytest.raises(ValueError, match="not in the split"):
        rotation_split(fixed, ["nope"])


def test_rotation_drops_a_group_shared_with_a_held_species(fixed):
    fixed.loc[fixed["path"] == "A/s2/train0.jpg", "group"] = "A-s1-train0"
    out, info = rotation_split(fixed, ["s2"])
    assert info["dropped_shared_group"] == 1 and "A/s1/train0.jpg" not in set(out["path"])


def test_similarity_is_measured_against_the_train_rows_of_the_frame():
    frame = pd.DataFrame({"path": ["tr", "va", "te", "gone"],
                          "split": ["train", "val", "test", "unknown"]})
    paths = ["gone", "te", "tr", "va"]
    vectors = np.array([[0.0, 1.0], [0.6, 0.8], [1.0, 0.0], [0.96, 0.28]], dtype=np.float32)
    emb = np.repeat(vectors[None], 8, axis=0)                      # the same in all 8 views
    out = add_similarity(frame, paths, emb)
    sim = dict(zip(out["path"], out["leak_sim"], strict=True))
    assert sim["va"] == pytest.approx(0.96) and sim["te"] == pytest.approx(0.6)
    assert np.isnan(sim["tr"]) and np.isnan(sim["gone"])           # "gone" is not in train
    assert similarity_counts(out) == {"val": {"0.95": 1, "0.97": 0},
                                      "test": {"0.95": 0, "0.97": 0}}


def test_main_writes_files_and_does_not_overwrite(fixed, tmp_path):
    fixed.to_csv(tmp_path / "split.csv", index=False)
    (tmp_path / "p.yaml").write_text(json.dumps(CFG), encoding="utf-8")
    (tmp_path / "c.yaml").write_text(json.dumps({"classes": CLASSES}), encoding="utf-8")
    args = ["--split", str(tmp_path / "split.csv"), "--config", str(tmp_path / "p.yaml"),
            "--classes", str(tmp_path / "c.yaml"), "--no-similarity",
            "--out-root", str(tmp_path / "out")]
    main(args)
    names = sorted(p.name for p in (tmp_path / "out").iterdir())
    assert names == ["lodo_A", "lodo_B", "rotation_1", "rotation_2"]
    for name in names:
        load_split(tmp_path / "out" / name / "split.csv")
    main(args)                                                   # identical content is fine
    target = tmp_path / "out" / "lodo_A" / "split.csv"
    target.write_text(target.read_text(encoding="utf-8") + "x", encoding="utf-8")
    with pytest.raises(FileExistsError):
        main(args)
    assert len(build_all(fixed, CFG, CLASSES)) == 4

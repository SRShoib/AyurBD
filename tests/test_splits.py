"""Split rules in ayurleaf.data.make_splits (synthetic manifest)."""
from __future__ import annotations

import pandas as pd

from ayurleaf.config import Config
from ayurleaf.data import load_manifest, make_splits


def synthetic_manifest(path) -> str:
    """6 species x 40 images in groups of 2, plus 20 unknown_test images of one extra species."""
    rows = []
    for s in range(6):
        for i in range(40):
            rows.append({"path": f"s{s}/{i}.jpg", "species": f"Sp {s}", "source": f"D{s % 2}",
                         "group": f"s{s}/{i - i % 2}.jpg", "role": "class"})
    for i in range(20):
        rows.append({"path": f"u/{i}.jpg", "species": "Genus sp.", "source": "D0",
                     "group": f"u/{i}.jpg", "role": "unknown_test"})
    out = path / "manifest.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    return str(out)


def test_unknown_test_role_goes_to_unknown_split_only(tmp_path) -> None:
    df = load_manifest(synthetic_manifest(tmp_path))
    for seed in (0, 1, 2):
        splits = make_splits(df, Config(seed=seed))
        assert set(splits["unknown"].species) == {"Genus sp."}
        assert len(splits["unknown"]) == 20
        for name in ("train", "val", "test"):
            assert (splits[name].role == "class").all(), name


def test_unknown_test_role_also_excluded_in_leave_one_dataset_out(tmp_path) -> None:
    df = load_manifest(synthetic_manifest(tmp_path))
    splits = make_splits(df, Config(holdout_source="D0"))
    assert "Genus sp." not in set(pd.concat([splits[k] for k in ("train", "val", "test")]).species)
    assert len(splits["unknown"]) == 20


def test_no_group_overlap_across_splits(tmp_path) -> None:
    df = load_manifest(synthetic_manifest(tmp_path))
    splits = make_splits(df, Config(seed=0))
    groups = {k: set(splits[k].group) for k in ("train", "val", "test")}
    assert not groups["train"] & groups["val"]
    assert not groups["train"] & groups["test"]
    assert not groups["val"] & groups["test"]


def test_lodo_drops_pool_images_that_share_a_group_with_the_test_source(tmp_path) -> None:
    df = load_manifest(synthetic_manifest(tmp_path))
    # Sp 0 lives in D0; give two D1 images (Sp 2) a twin in D0 by putting a D0 image of Sp 2
    # into the same group
    extra = pd.DataFrame([
        {"path": "x/twin.jpg", "species": "Sp 2", "source": "D1", "group": "s2/0.jpg",
         "role": "class"},
    ])
    df = pd.concat([df, extra], ignore_index=True)  # Sp 2 rows are source D0 (2 % 2 == 0)
    splits = make_splits(df, Config(holdout_source="D1"))
    assert set(splits["dropped"].path) == {"s2/0.jpg", "s2/1.jpg"}
    test_groups = set(splits["test"].group)
    for name in ("train", "val"):
        assert not set(splits[name].group) & test_groups, name
    assert "x/twin.jpg" in set(splits["test"].path)


def test_random_split_drops_nothing(tmp_path) -> None:
    splits = make_splits(load_manifest(synthetic_manifest(tmp_path)), Config(seed=0))
    assert splits["dropped"].empty


def test_leaf_dataset_applies_exif_orientation(tmp_path) -> None:
    from PIL import Image
    from torchvision import transforms as T

    from ayurleaf.data import LeafDataset

    path = tmp_path / "rotated.jpg"
    exif = Image.Exif()
    exif[274] = 6  # "rotate 90 CW to display": a 40x20 file is shown as 20x40
    Image.new("RGB", (40, 20), "green").save(path, exif=exif)
    df = pd.DataFrame({"path": [str(path)], "species": ["X"], "source": ["D"]})
    x, y, s = LeafDataset(df, {"X": 0}, {"D": 0}, T.ToTensor())[0]
    assert tuple(x.shape) == (3, 40, 20) and (y, s) == (0, 0)


def test_role_defaults_to_class(tmp_path) -> None:
    p = tmp_path / "m.csv"
    pd.DataFrame({"path": ["a.jpg"], "species": ["X"], "source": ["D"]}).to_csv(p, index=False)
    assert load_manifest(str(p)).role.tolist() == ["class"]

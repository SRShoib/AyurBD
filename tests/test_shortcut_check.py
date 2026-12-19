"""Background shortcut check: mask placement, the greyed versions and the references."""
import numpy as np
import pandas as pd
import pytest
from PIL import Image

from ayurleaf.preprocess import PreprocessConfig, letterbox, preprocess_image
from ml.tools.shortcut_check import (
    as_saved,
    crop_versions,
    letterbox_geometry,
    mask_record,
    reference_scores,
    regions,
    removed_variants,
    scores,
    verify_masks,
    visible_share,
    widened,
)

FILL = (124, 116, 104)


def _leaf_photo(w=400, h=200):
    img = Image.new("RGB", (w, h), (230, 230, 230))
    img.paste((40, 140, 40), (100, 50, 200, 150))
    return img


def _mask_fn(img):
    a = np.asarray(img.convert("RGB"), dtype=int)
    return np.where(a[..., 1] - a[..., 0] > 50, 255, 0).astype(np.uint8)


def test_letterbox_geometry_matches_letterbox():
    img = Image.new("RGB", (333, 111), (255, 0, 0))
    new_w, new_h, left, top = letterbox_geometry(333, 111, 64)
    out = np.asarray(letterbox(img, 64, FILL))
    red = (out[..., 0] == 255) & (out[..., 1] == 0)
    rows, cols = np.nonzero(red)
    assert (cols.min(), rows.min(), cols.max() + 1, rows.max() + 1) == (
        left, top, left + new_w, top + new_h)


def test_mask_record_repeats_the_preprocessing():
    cfg = PreprocessConfig()
    alpha, record = mask_record(_leaf_photo(), _mask_fn, cfg)
    _, info = preprocess_image(_leaf_photo(), _mask_fn, cfg)
    assert record["status"] == info["status"] == "ok"
    assert record["coverage"] == info["coverage"]
    assert record["crop_share"] == info["crop_share"]
    assert (alpha > 127).sum() == pytest.approx(100 * 100, rel=0.05)
    assert record["box_left"] == pytest.approx(0.25, abs=0.01)
    assert record["box_bottom"] == pytest.approx(0.75, abs=0.01)


def test_greyed_versions_remove_the_right_pixels():
    cfg = PreprocessConfig()
    alpha, record = mask_record(_leaf_photo(), _mask_fn, cfg)
    photo = letterbox(_leaf_photo(), 512, FILL)
    leaf, box = regions(Image.fromarray(alpha), record, 512)
    out = {k: np.asarray(v) for k, v in removed_variants(photo, leaf, box, FILL).items()}
    centre, paper = (256, 192), (256, 420)
    assert tuple(out["leaf_only"][paper]) == FILL
    assert out["leaf_only"][centre][1] > 120
    assert tuple(out["background_only"][centre]) == FILL
    assert tuple(out["background_only"][paper]) != FILL
    assert tuple(out["box_removed"][centre]) == FILL
    original = np.asarray(photo)
    green = (original[..., 1].astype(int) - original[..., 0]) > 50
    for name in ("background_only", "box_removed"):
        assert (np.asarray(out[name])[green] == FILL).all()     # no leaf colour is left
    only, boxed = (visible_share(widened(w), 400, 200, 512) for w in (leaf, leaf | box))
    assert 0.5 < boxed <= only < 1.0


@pytest.mark.parametrize("size", [(400, 200), (1600, 800)])     # without and with rescaling
def test_crop_versions_repeat_the_pre_pipeline(size):
    cfg = PreprocessConfig()
    photo = _leaf_photo(*size) if size == (400, 200) else _leaf_photo().resize(size)
    alpha, _ = mask_record(photo, _mask_fn, cfg)
    expected = as_saved(preprocess_image(photo, _mask_fn, cfg)[0])
    out, visible = crop_versions(photo, alpha, cfg)
    assert np.array_equal(np.asarray(out["cutout"]), np.asarray(expected))
    centre = (256, 256)
    paper = np.asarray(out["crop_background"])
    assert np.abs(paper[centre].astype(int) - np.asarray(expected)[centre].astype(int)).max() < 8
    grey = np.asarray(out["crop_leaf_greyed"]).astype(int)
    assert np.abs(grey[centre] - FILL).max() < 8                # the leaf is gone
    assert paper.astype(int).sum(axis=2).max() > 600            # the white paper is back
    assert 0.0 < visible < 0.6


def test_box_removed_hides_the_outline_of_an_irregular_leaf():
    photo = Image.new("RGB", (64, 64), (230, 230, 230))
    leaf = np.zeros((64, 64), dtype=bool)
    leaf[20:40, 20:24] = True
    leaf[36:40, 20:44] = True                                    # an L shape
    box = np.zeros_like(leaf)
    box[20:40, 20:44] = True
    out = removed_variants(photo, leaf, box, FILL, dilate=0)
    greyed = (np.asarray(out["box_removed"]) == FILL).all(axis=2)
    assert (greyed == box).all()
    outline = (np.asarray(out["background_only"]) == FILL).all(axis=2)
    assert (outline == leaf).all()


def test_widened_grows_diagonally_too():
    where = np.zeros((9, 9), dtype=bool)
    where[4, 4] = True
    assert widened(where, 2).sum() == 25
    assert (widened(where, 0) == where).all()


def test_verify_masks_counts_differences():
    index = pd.DataFrame({"src_path": ["a", "b"], "status": ["ok", "ok"],
                          "coverage": [0.2, 0.3], "crop_share": [0.5, 0.6]})
    manifest = index.assign(coverage=[0.2, 0.31])
    assert verify_masks(index, manifest) == {
        "images": 2, "status_differs": 0, "coverage_differs": 1, "crop_share_differs": 0}
    with pytest.raises(ValueError):
        verify_masks(index, manifest.iloc[:1])


def test_reference_scores_use_train_frequencies_only():
    train = pd.DataFrame({"species": ["a"] * 3 + ["b"] * 2, "source": ["s", "s", "s", "t", "s"]})
    test = pd.DataFrame({"species": ["a", "b", "b"], "source": ["s", "t", "t"]})
    ref = reference_scores(train, test, ["a", "b"])
    assert ref["majority class"]["accuracy"] == pytest.approx(1 / 3)
    assert ref["majority class per source"]["accuracy"] == 1.0
    assert ref["chance, all species"]["accuracy"] == 0.5
    # source s has both species in train (1/2 each), source t only b (1 for its two b images)
    assert ref["chance within source"]["accuracy"] == pytest.approx((0.5 + 1 + 1) / 3)


def test_scores_per_source():
    out = scores(np.array([0, 1, 1]), np.array([0, 1, 0]), np.array(["s", "s", "t"]), 2)
    assert out["accuracy"] == pytest.approx(2 / 3)
    assert out["per_source_accuracy"] == {"s": 1.0, "t": 0.0}

"""Enhancement settings and the by-eye comparison page."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from PIL import Image
from skimage import color

from ayurleaf.preprocess import PreprocessConfig, clahe_u8, enhance
from ml.tools.enhance_compare import render, run, variants

CFG = PreprocessConfig(size=64, max_side=128, green_min_share=2.0)


def dull_photo() -> Image.Image:
    """A low-contrast, mid-grey-green textured photo (lightness far from 0 and 100)."""
    rng = np.random.default_rng(0)
    arr = np.array([90, 120, 70]) + rng.normal(0, 8, (384, 512, 3))
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def lab(img: Image.Image) -> np.ndarray:
    return color.rgb2lab(np.asarray(img, dtype=np.float64) / 255.0)


def test_zero_clip_means_no_enhancement() -> None:
    img = dull_photo()
    assert np.array_equal(np.asarray(enhance(img, replace(CFG, clahe_clip=0.0))), np.asarray(img))


def test_mild_changes_little_does_not_stretch_and_leaves_colour() -> None:
    img = dull_photo()
    before = lab(img)
    current = lab(enhance(img, variants(CFG)["strong"]))
    mild = lab(enhance(img, variants(CFG)["mild"]))
    span = np.ptp(before[..., 0])
    assert np.ptp(current[..., 0]) > 3 * span                    # current: full-range stretch
    assert np.ptp(mild[..., 0]) < 2.6 * span                     # mild: gain bounded by the clip
    assert np.abs(mild[..., 1:] - before[..., 1:]).mean() < 1.0      # a, b (rounding only)
    assert np.abs(mild[..., 0] - before[..., 0]).mean() < np.abs(
        current[..., 0] - before[..., 0]).mean()


def test_opencv_clahe_clip_limits_the_contrast_gain() -> None:
    rng = np.random.default_rng(1)
    # uneven size; tiles must be photo-sized: with a few hundred pixels per tile the limit is 1
    channel = np.clip(rng.normal(120, 6, (384, 514)), 0, 255).astype(np.uint8)
    mild, strong = clahe_u8(channel, 1.5, 8), clahe_u8(channel, 40.0, 8)
    assert mild.shape == channel.shape and mild.dtype == np.uint8
    # slope is at most the clip limit plus the spread excess (1), far below the unclipped case
    assert channel.std() <= mild.std() <= 2.6 * channel.std() < strong.std()


def test_opencv_clahe_keeps_smooth_paper_smooth() -> None:
    """A soft gradient must not turn into blocks (what scikit-image did at a low clip limit)."""
    ramp = np.tile(np.linspace(150, 210, 256), (256, 1)).astype(np.uint8)
    out = clahe_u8(ramp, 1.5, 8).astype(int)
    assert np.abs(np.diff(out, axis=1)).max() <= 6 and np.abs(np.diff(out, axis=0)).max() <= 1


def test_unknown_method_is_an_error() -> None:
    with pytest.raises(ValueError, match="clahe_method"):
        enhance(dull_photo(), replace(CFG, clahe_method="x"))


def test_variants() -> None:
    v = variants(CFG)
    assert v["strong"].clahe_method == "skimage" and v["none"].clahe_clip == 0.0
    assert v["mild"].clahe_clip == 1.5 and v["mild"].clahe_method == "opencv"


def test_page_has_four_columns_and_one_mask_per_image(tmp_path) -> None:
    dull_photo().save(tmp_path / "a.png")
    calls = []

    def mask(img: Image.Image) -> np.ndarray:
        calls.append(1)
        alpha = np.zeros((img.height, img.width), dtype=np.uint8)
        alpha[20:100, 20:120] = 255
        return alpha

    sample = pd.DataFrame([{"path": "a.png", "species": "A b", "source": "S"}])
    rows = run(sample, mask, CFG, tmp_path)
    assert len(calls) == 1 and list(rows[0]["variants"]) == ["strong", "mild", "none"]
    assert rows[0]["variants"]["none"]["change"]["contrast"] == 1.0
    page = render(rows, CFG)
    assert page.count("<img ") == 4 and page.count("<th>") == 4

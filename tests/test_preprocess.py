"""Preprocessing core and the rembg comparison sampler (fake mask function, no model needed)."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from ayurleaf.preprocess import (
    PreprocessConfig,
    enhance,
    letterbox,
    limit_side,
    mask_stats,
    preprocess_image,
    raw_image,
)
from ml.tools.rembg_compare import sample_images

CFG = PreprocessConfig(size=64, max_side=128)
# the noise "photos" are not leaves: switch the green check off where it is not under test
CFG_NOGREEN = PreprocessConfig(size=64, max_side=128, green_min_share=2.0, mask_mode="u2net")


def photo(w=200, h=100, seed=0) -> Image.Image:
    rng = np.random.default_rng(seed)
    base = rng.integers(60, 200, (h, w, 3), dtype=np.uint8)
    return Image.fromarray(base)


def disc_mask(img: Image.Image, radius_frac=0.3) -> np.ndarray:
    w, h = img.size
    yy, xx = np.mgrid[:h, :w]
    inside = (xx - w / 2) ** 2 + (yy - h / 2) ** 2 < (radius_frac * min(w, h)) ** 2
    return (inside * 255).astype(np.uint8)


def test_letterbox_keeps_aspect_ratio_and_pads_with_fill() -> None:
    out = letterbox(photo(200, 100), 64, (1, 2, 3))
    arr = np.array(out)
    assert out.size == (64, 64)
    assert tuple(arr[0, 0]) == (1, 2, 3) and tuple(arr[63, 63]) == (1, 2, 3)  # padded rows
    assert tuple(arr[32, 32]) != (1, 2, 3)                                    # image in the middle
    assert tuple(letterbox(photo(64, 64), 64, (1, 2, 3)).getpixel((0, 0))) != (1, 2, 3)


def test_pipeline_output_is_square_deterministic_and_masks_the_background() -> None:
    img = photo()
    a, info = preprocess_image(img, disc_mask, CFG_NOGREEN)
    b, _ = preprocess_image(img, disc_mask, CFG_NOGREEN)
    assert a.size == (64, 64) and np.array_equal(np.array(a), np.array(b))
    assert info["status"] == "ok" and 0.05 < info["coverage"] < 0.95
    # a corner of the photo (background) becomes the constant fill; the centre is still the leaf
    arr = np.array(a)
    assert tuple(arr[18, 5]) == CFG.fill or tuple(arr[18, 5]) == (124, 116, 104)
    assert tuple(arr[32, 32]) != CFG.fill


@pytest.mark.parametrize("mask, reason", [
    (lambda im: np.zeros((im.size[1], im.size[0]), np.uint8), "coverage_low"),
    (lambda im: np.full((im.size[1], im.size[0]), 255, np.uint8), "coverage_high"),
])
def test_failed_mask_falls_back_to_the_enhanced_unmasked_image(mask, reason) -> None:
    img = photo()
    out, info = preprocess_image(img, mask, CFG_NOGREEN)
    assert info["status"] == "fallback" and info["reason"] == reason
    assert out.size == (64, 64)
    expect = letterbox(enhance(limit_side(img, CFG.max_side), CFG), 64, CFG.fill)
    assert np.array_equal(np.array(out), np.array(expect))   # image is never dropped


def test_fragmented_mask_is_flagged() -> None:
    alpha = np.zeros((100, 100), np.uint8)
    alpha[5:15, 5:15] = 255            # three equal blobs: largest holds a third of the foreground
    alpha[40:50, 40:50] = 255
    alpha[80:90, 80:90] = 255
    st = mask_stats(alpha, PreprocessConfig(min_coverage=0.01, min_largest_component=0.6))
    assert st["status"] == "fallback" and st["reason"] == "fragmented"
    assert st["largest_component"] == pytest.approx(1 / 3, abs=0.01)


def test_enhance_changes_lightness_but_keeps_shape_and_is_deterministic() -> None:
    img = photo(80, 80)
    a, b = enhance(img, CFG), enhance(img, CFG)
    assert a.size == img.size and np.array_equal(np.array(a), np.array(b))
    assert not np.array_equal(np.array(a), np.array(img))


def test_raw_image_is_orientation_corrected_letterbox_only() -> None:
    img = photo(120, 60)
    exif = img.getexif()
    exif[0x0112] = 6                     # rotate 270 -> becomes 60 wide x 120 tall
    rotated = Image.open(_save(img, exif))
    out = raw_image(rotated, CFG)
    arr = np.array(out)
    assert out.size == (64, 64)
    assert tuple(arr[32, 0]) == CFG.fill and tuple(arr[32, 63]) == CFG.fill   # side padding


def _save(img, exif):
    import io
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif)
    buf.seek(0)
    return buf


def test_config_hash_changes_with_parameters() -> None:
    assert PreprocessConfig().sha256() != PreprocessConfig(clahe_clip=0.03).sha256()
    assert PreprocessConfig.from_yaml("ml/configs/preprocess.yaml").size == 512


def test_rembg_sample_uses_train_only_and_spreads_over_sources() -> None:
    rows = []
    for sp in ("A a", "B b"):
        for i in range(30):
            rows.append(dict(path=f"{sp}/{i}.jpg", species=sp, source=f"S{i % 3}",
                             group=f"{sp}{i}", role="class",
                             split="train" if i < 20 else "test"))
    for i in range(5):
        rows.append(dict(path=f"u/{i}.jpg", species="Gen sp.", source="S0", group=f"u{i}",
                         role="unknown_test", split="unknown"))
    df = pd.DataFrame(rows)
    s = sample_images(df, per_class=3, n_unknown=2, seed=0)
    assert set(s["split"]) <= {"train", "unknown"}
    assert len(s) == 3 + 3 + 2
    for sp in ("A a", "B b"):
        assert s[s["species"] == sp]["source"].nunique() == 3
    assert s.equals(sample_images(df, 3, 2, 0))


def _split_frame() -> pd.DataFrame:
    rows = []
    for sp in ("A a", "Moringa oleifera"):
        for i in range(30):
            rows.append(dict(path=f"{sp}/{i}.jpg", species=sp, source=f"S{i % 3}",
                             group=f"{sp}{i}", role="class", split="train" if i < 20 else "test"))
    return pd.DataFrame(rows)


def test_rembg_sample_adds_hard_cases_and_requested_paths_without_overlap() -> None:
    df = _split_frame()
    lookup = pd.concat([df, pd.DataFrame([dict(path="x/cut.jpg", species="B b", source="S9",
                                               group="gx", role="class", split="test")])])
    s = sample_images(df, 3, 0, 0, hard_species=["Moringa oleifera"], hard_per_species=4,
                      extra_paths=["x/cut.jpg"], lookup=lookup)
    assert s["path"].is_unique
    assert list(s["set"].iloc[:1]) == ["requested"] and s["path"].iloc[0] == "x/cut.jpg"
    hard = s[s["set"] == "hard"]
    assert len(hard) == 4 and set(hard["species"]) == {"Moringa oleifera"}
    assert set(s[s["set"] != "requested"]["path"]) <= set(df[df["split"] == "train"]["path"])
    with pytest.raises(ValueError, match="not in the manifest"):
        sample_images(df, 3, 0, 0, extra_paths=["nope.jpg"], lookup=lookup)


def test_green_check_flags_a_mask_that_erased_the_green_leaf() -> None:
    from ayurleaf.preprocess import green_check

    img = Image.new("RGB", (100, 100), (230, 230, 230))
    arr = np.array(img)
    arr[30:70, 30:70] = (40, 140, 50)                       # 16 % of the image is leaf green
    img = Image.fromarray(arr)
    on_leaf = np.zeros((100, 100), np.uint8)
    on_leaf[30:70, 30:70] = 255
    off_leaf = np.zeros((100, 100), np.uint8)
    off_leaf[0:25, 0:100] = 255                              # plausible blob, but on the background
    ok, bad = green_check(img, on_leaf, CFG), green_check(img, off_leaf, CFG)
    assert ok["green_share"] == pytest.approx(0.16, abs=0.01) and ok["green_kept"] > 0.99
    assert not ok["green_lost"] and bad["green_lost"] and bad["green_kept"] < 0.01


def test_green_check_ignores_images_without_much_green_and_pipeline_falls_back() -> None:
    from ayurleaf.preprocess import green_check

    grey = Image.new("RGB", (80, 80), (120, 120, 125))
    assert not green_check(grey, np.zeros((80, 80), np.uint8), CFG)["green_lost"]
    arr = np.full((80, 80, 3), 235, np.uint8)
    arr[20:60, 20:60] = (40, 140, 50)
    img = Image.fromarray(arr)
    wrong = np.zeros((80, 80), np.uint8)
    wrong[0:15, 0:80] = 255                      # background only, not touching the green leaf
    out, info = preprocess_image(img, lambda im: wrong, replace(CFG, mask_mode="u2net"))
    assert info["status"] == "fallback" and info["reason"] == "green_lost"
    assert out.size == (64, 64)


def _leaf_on_paper(second_leaf: bool = False) -> Image.Image:
    arr = np.full((100, 100, 3), 232, np.uint8)
    arr[20:80, 20:50] = (40, 140, 50)                       # leaf
    arr[40:44, 30:34] = (232, 232, 232)                     # small highlight hole (16 px)
    if second_leaf:
        arr[20:80, 70:90] = (40, 140, 50)                   # not connected to the first
    return Image.fromarray(arr)


def _half_mask() -> np.ndarray:
    alpha = np.zeros((100, 100), np.uint8)
    alpha[20:50, 20:50] = 200                               # only the upper half, soft value
    return alpha


def test_repair_adds_connected_green_and_fills_small_holes() -> None:
    from ayurleaf.preprocess import repair_mask

    out, info = repair_mask(_leaf_on_paper(), _half_mask(), CFG)
    assert (out[50:80, 20:50] == 255).all()                  # the cut-off half is back
    assert (out[40:44, 30:34] > CFG.alpha_threshold).all()   # hole filled
    assert out[25, 25] == 200                                # far from the cut: value kept
    assert out[10, 10] == 0 and out[50, 60] == 0             # paper stays background
    assert info["added_green_share"] == pytest.approx(0.09)
    assert info["filled_hole_share"] <= CFG.repair_max_hole


def test_repair_does_not_reach_unconnected_green_and_leaves_large_gaps() -> None:
    from ayurleaf.preprocess import repair_mask

    out, _ = repair_mask(_leaf_on_paper(second_leaf=True), _half_mask(), CFG)
    assert (out[20:80, 70:90] == 0).all()
    ring = np.zeros((100, 100), np.uint8)
    ring[10:90, 10:90] = 255
    ring[30:70, 30:70] = 0                                   # 16 % of the image: a real gap
    grey = Image.new("RGB", (100, 100), (230, 230, 230))
    filled, info = repair_mask(grey, ring, CFG)
    assert (filled[30:70, 30:70] == 0).all() and info["filled_hole_share"] == 0.0


def test_repair_cannot_grow_from_an_empty_mask() -> None:
    from ayurleaf.preprocess import repair_mask

    empty = np.zeros((100, 100), np.uint8)
    out, info = repair_mask(_leaf_on_paper(), empty, CFG)
    assert not out.any() and info["added_green_share"] == 0.0


def test_pipeline_falls_back_when_the_repaired_mask_keeps_under_90_percent() -> None:
    img = _leaf_on_paper(second_leaf=True)                  # second leaf = 40 % of the green
    cfg = replace(CFG, mask_mode="repair", binary_mask=False)
    _, info = preprocess_image(img, lambda im: _half_mask(), cfg)
    assert info["status"] == "fallback" and info["reason"] == "green_lost"
    assert 0.55 < info["green_kept"] < 0.9
    _, ok = preprocess_image(_leaf_on_paper(), lambda im: _half_mask(), cfg)
    assert ok["status"] == "ok" and ok["green_kept"] > 0.99 and ok["added_green_share"] > 0


def test_config_file_holds_the_chosen_settings_and_matches_the_defaults() -> None:
    cfg = PreprocessConfig.from_yaml("ml/configs/preprocess.yaml")
    assert cfg == PreprocessConfig()                       # no drift between code and file
    assert (cfg.clahe_method, cfg.clahe_clip) == ("opencv", 1.5)
    assert (cfg.mask_mode, cfg.binary_mask, cfg.green_min_kept) == ("combined", True, 0.90)
    assert (cfg.min_coverage, cfg.min_largest_component, cfg.max_border_share) == (0.01, 0.0, 0.90)
    assert (cfg.green_hue_min, cfg.green_hue_max, cfg.green_min_val) == (50, 200, 0.06)
    assert (cfg.repair_max_hole, cfg.hole_paper_delta) == (0.02, 6.0)
    assert (cfg.crop_to_leaf, cfg.crop_margin, cfg.crop_piece_share) == (True, 0.10, 0.05)


def test_repair_leaves_no_half_transparent_seam_along_the_old_cut() -> None:
    from ayurleaf.preprocess import repair_mask

    ramp = np.zeros((100, 100), np.uint8)                    # network edge fading inside the leaf
    ramp[20:45, 20:50] = 255
    for i, value in enumerate((220, 190, 160, 130, 100, 60)):
        ramp[45 + i, 20:50] = value
    out, _ = repair_mask(_leaf_on_paper(), ramp, CFG)
    assert (out[21:80, 21:49] == 255).all()
    hard = repair_mask(_leaf_on_paper(), ramp, replace(CFG, repair_rim=0))[0]
    assert hard[47, 30] == 160                               # the seam the rim removes


def test_clahe_pads_like_opencv_when_one_side_is_not_divisible() -> None:
    from ayurleaf.preprocess import clahe_u8

    channel = np.random.default_rng(0).integers(80, 160, (384, 514)).astype(np.uint8)
    out = clahe_u8(channel, 1.5, 8)
    padded = np.pad(channel, ((0, 8), (0, 6)), mode="reflect")     # both sides padded
    assert np.array_equal(out, clahe_u8(padded, 1.5, 8)[:384, :514])


def test_combined_mask_is_the_binary_union_of_network_and_leaf_green() -> None:
    from ayurleaf.preprocess import combined_mask

    img = _leaf_on_paper(second_leaf=True)
    alpha = _half_mask()
    alpha[5:12, 5:30] = 200                                  # non-green part the network found
    alpha[90:95, 90:95] = 60                                 # faint ghost: below the threshold
    out, info = combined_mask(img, alpha, CFG)
    assert set(np.unique(out)) == {0, 255}
    assert (out[22:78, 72:88] == 255).all()                  # unconnected green leaf included
    assert (out[7:10, 8:27] == 255).all() and out[92, 92] == 0 and out[50, 60] == 0
    assert info["added_green_share"] > 0.1 and info["removed_share"] == pytest.approx(0, abs=0.001)


def test_combined_mask_drops_specks_and_keeps_thin_blades_and_frame_edges() -> None:
    from ayurleaf.preprocess import combined_mask

    arr = np.full((200, 200, 3), 232, np.uint8)
    arr[0:200, 40:46] = (40, 140, 50)                        # 6 px blade running out of the frame
    arr[0:60, 140:200] = (40, 140, 50)                       # leaf in the corner
    arr[120:123, 100:103] = (40, 140, 50)                    # speck
    out, _ = combined_mask(Image.fromarray(arr), np.zeros((200, 200), np.uint8), CFG)
    assert (out[:, 42:44] == 255).all()                      # blade kept, also at both edges
    assert out[0, 199] == 255 and out[0, 141] == 255         # corner leaf not eaten at the frame
    assert (out[118:126, 98:106] == 0).all()                 # speck removed


def test_mask_covering_the_whole_frame_edge_falls_back() -> None:
    ring = np.zeros((100, 100), np.uint8)
    ring[0:100, 0:100] = 255
    ring[10:90, 10:90] = 0                                   # 36 % coverage, border all foreground
    st = mask_stats(ring, CFG)
    assert st["reason"] == "all_borders" and st["border_share"] == 1.0
    cross = np.zeros((100, 100), np.uint8)
    cross[45:55, :] = cross[:, 45:55] = 255                  # touches all sides, frame mostly free
    st = mask_stats(cross, CFG)
    assert st["status"] == "ok" and st["touches_all_sides"] and st["border_share"] < 0.2


def test_binary_mask_removes_half_transparency_and_bad_mode_is_an_error() -> None:
    from ayurleaf.preprocess import build_mask

    ramp = np.tile(np.arange(0, 250, 5, dtype=np.uint8), (50, 2))[:, :100]
    img = Image.new("RGB", (100, 50), (230, 230, 230))
    out, _ = build_mask(img, ramp, replace(CFG, mask_mode="u2net"))
    assert set(np.unique(out)) == {0, 255}
    with pytest.raises(ValueError, match="mask_mode"):
        build_mask(img, ramp, replace(CFG, mask_mode="x"))


def test_combined_mask_fills_small_enclosed_holes_but_keeps_gaps_and_notches() -> None:
    from ayurleaf.preprocess import combined_mask

    arr = np.full((200, 200, 3), 232, np.uint8)
    arr[20:180, 20:180] = (40, 140, 50)
    arr[40:60, 40:60] = (232, 232, 232)                      # glare: 1 % of the image, enclosed
    arr[100:140, 100:140] = (232, 232, 232)                  # gap: 4 % of the image, enclosed
    arr[80:90, 0:40] = (232, 232, 232)                       # notch open to the outside
    size_only = replace(CFG, hole_paper_delta=0.0)           # the size rule on its own
    out, info = combined_mask(Image.fromarray(arr), np.zeros((200, 200), np.uint8), size_only)
    assert (out[42:58, 42:58] == 255).all()
    assert (out[104:136, 104:136] == 0).all() and (out[83:87, 25:38] == 0).all()
    assert info["filled_hole_share"] == pytest.approx(0.01, abs=0.002)


def test_paper_coloured_holes_can_be_left_open_while_glare_is_filled() -> None:
    from ayurleaf.preprocess import combined_mask

    arr = np.full((200, 200, 3), (232, 224, 236), np.uint8)  # faintly pink paper
    arr[20:180, 20:180] = (40, 140, 50)
    arr[40:60, 40:60] = (205, 232, 205)                      # glare: pale, but greenish
    arr[120:140, 120:140] = (190, 184, 194)                  # paper gap in shadow
    img, none = Image.fromarray(arr), np.zeros((200, 200), np.uint8)
    every, _ = combined_mask(img, none, replace(CFG, green_min_sat=0.3, hole_paper_delta=0.0))
    assert (every[45:55, 45:55] == 255).all() and (every[125:135, 125:135] == 255).all()
    some, _ = combined_mask(img, none, replace(CFG, green_min_sat=0.3, hole_paper_delta=6.0))
    assert (some[45:55, 45:55] == 255).all() and (some[125:135, 125:135] == 0).all()


def test_crop_box_ignores_specks_adds_a_margin_and_stays_in_the_frame() -> None:
    from ayurleaf.preprocess import crop_box

    alpha = np.zeros((100, 200), np.uint8)
    alpha[40:60, 50:150] = 255                               # leaf, 100 x 20
    alpha[5:7, 190:192] = 255                                # speck, 0.2 % of the leaf
    assert crop_box(alpha, CFG) == (40, 30, 160, 70)         # margin 10 px = 10 % of 100
    alpha[0:20, 0:20] = 255                                  # second piece, 20 % of the leaf
    assert crop_box(alpha, CFG) == (0, 0, 165, 75)           # margin 15, clipped at the frame
    assert crop_box(np.zeros((10, 10), np.uint8), CFG) is None


def _small_leaf_photo() -> tuple[Image.Image, np.ndarray]:
    arr = np.full((1200, 1600, 3), 232, np.uint8)
    arr[450:750, 760:840] = (40, 140, 50)                    # 80 x 300 px leaf in a large photo
    alpha = np.zeros((150, 200), np.uint8)                   # its mask on the 200 px copy
    alpha[56:94, 95:105] = 255
    return Image.fromarray(arr), alpha


def test_small_leaf_fills_the_output_from_original_pixels_without_stretching() -> None:
    from PIL import ImageFilter

    img, alpha = _small_leaf_photo()
    cfg = replace(CFG, size=128, max_side=200, clahe_clip=0.0)
    out, info = preprocess_image(img, lambda im: alpha, cfg)
    assert info["status"] == "ok" and info["crop_share"] < 0.05 and info["out_scale"] <= 1.01
    leaf = np.asarray(out.filter(ImageFilter.MedianFilter(3)), dtype=int)
    ys, xs = np.nonzero((leaf[..., 1] > 130) & (leaf[..., 0] < 70))
    height, width = ys.max() - ys.min() + 1, xs.max() - xs.min() + 1
    assert height > 90 and 3.0 < height / width < 4.5        # fills the frame, still 1:3.75
    flat, info = preprocess_image(img, lambda im: alpha, replace(cfg, crop_to_leaf=False))
    assert info["crop_share"] == 1.0
    ys, _ = np.nonzero(np.asarray(flat, dtype=int)[..., 0] < 70)
    assert ys.max() - ys.min() < 35                          # without the crop it stays tiny


def test_fallback_images_are_not_cropped() -> None:
    img, _ = _small_leaf_photo()
    cfg = replace(CFG, size=128, max_side=200)
    _, info = preprocess_image(img, lambda im: np.full((150, 200), 255, np.uint8), cfg)
    assert info["status"] == "fallback" and info["crop_share"] == 1.0

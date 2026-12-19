"""Image preprocessing shared by training, the dataset tools and (Phase 5) the backend.

Only `letterbox` is needed by the training loaders. Background removal and enhancement are
added here in Phase 3 step 2 so that user photos in Phase 5 take exactly the same code path as
the training images. Heavy imports (rembg, OpenCV) must stay inside the functions that need
them, so that importing this module for training never requires them.
"""
from __future__ import annotations

import hashlib
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml
from PIL import Image, ImageOps

# ImageNet mean in 0-255 RGB: padding becomes ~0 after normalisation with the timm ImageNet stats.
DEFAULT_FILL: tuple[int, int, int] = (124, 116, 104)


def letterbox(
    img: Image.Image, size: int, fill: tuple[int, int, int] = DEFAULT_FILL
) -> Image.Image:
    """Scale `img` so its longest side is `size` (aspect ratio kept) and pad it to `size` x `size`.

    The image is centred on a `fill`-coloured square. Resizing uses bicubic resampling, which
    antialiases when shrinking. An image that already is `size` x `size` is returned as a copy.
    """
    img = img.convert("RGB")
    w, h = img.size
    if (w, h) == (size, size):
        return img.copy()
    scale = size / max(w, h)
    new_w, new_h = max(1, round(w * scale)), max(1, round(h * scale))
    resized = img.resize((new_w, new_h), Image.Resampling.BICUBIC)
    canvas = Image.new("RGB", (size, size), fill)
    canvas.paste(resized, ((size - new_w) // 2, (size - new_h) // 2))
    return canvas


MaskFn = Callable[[Image.Image], np.ndarray]
"""Takes an RGB PIL image, returns a uint8 alpha mask (H x W, 0 = background, 255 = leaf)."""


@dataclass(frozen=True)
class PreprocessConfig:
    """Fixed preprocessing parameters (see `ml/configs/preprocess.yaml`)."""

    size: int = 512
    max_side: int = 1024
    fill: tuple[int, int, int] = DEFAULT_FILL
    clahe_clip: float = 1.5         # meaning depends on clahe_method; 0 = no enhancement
    clahe_tiles: int = 8
    clahe_method: str = "opencv"    # opencv (clip as OpenCV's clipLimit) | skimage (clip 0-1)
    alpha_threshold: int = 127
    min_coverage: float = 0.01
    max_coverage: float = 0.95
    max_border_share: float = 0.90  # foreground share of the outermost pixel ring; >= 1 = off
    min_largest_component: float = 0.0  # 0 = the "fragmented" rule is off
    green_hue_min: float = 50.0     # leaf-colour hue range in degrees (HSV)
    green_hue_max: float = 200.0
    green_min_sat: float = 0.20
    green_min_val: float = 0.06
    green_min_share: float = 0.03   # green check applies if >= this share of the image is green
    green_min_kept: float = 0.90    # ... and fails if the mask keeps less than this share of it
    mask_mode: str = "combined"     # combined | repair | u2net (see build_mask)
    binary_mask: bool = True        # composite with a hard 0/255 mask (no half-transparency)
    close_px: int = 2               # combined: morphological closing (gaps up to about 2x this)
    open_px: int = 1                # combined: morphological opening (removes speckle and hairs)
    min_component: float = 0.001    # combined: blobs under this share of the image are dropped
    repair_max_hole: float = 0.02   # enclosed holes up to this share of the image are filled
    repair_rim: int = 8             # soft mask pixels this close to added ones become solid
    hole_paper_delta: float = 6.0   # combined: > 0 leaves holes of the paper's colour open
    mask_model: str = "u2net"       # rembg network that makes the mask
    crop_to_leaf: bool = True       # crop to the mask's main pieces before the letterbox
    crop_margin: float = 0.10       # added on each side, as a share of the box's longer side
    crop_piece_share: float = 0.05  # pieces under this share of the largest one do not set the box

    @classmethod
    def from_yaml(cls, path: str | Path) -> PreprocessConfig:
        """Load the parameters; unknown keys are an error."""
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        data["fill"] = tuple(data["fill"])
        return cls(**data)

    def sha256(self) -> str:
        """Short hash identifying these parameters (stored with preprocessed manifests)."""
        return hashlib.sha256(repr(self).encode()).hexdigest()[:16]


def limit_side(img: Image.Image, max_side: int) -> Image.Image:
    """Shrink so the longest side is at most `max_side` (never enlarges)."""
    w, h = img.size
    if max(w, h) <= max_side:
        return img
    s = max_side / max(w, h)
    return img.resize((max(1, round(w * s)), max(1, round(h * s))), Image.Resampling.BICUBIC)


def clahe_u8(channel: np.ndarray, clip_limit: float, tiles: int) -> np.ndarray:
    """CLAHE on a uint8 channel, following OpenCV's `createCLAHE` algorithm (256 bins).

    Including its padding: if either side is not divisible by `tiles`, both are padded at the
    bottom/right (a side that is divisible gets a full `tiles` pixels). Not compared pixel by
    pixel with OpenCV, which is not installed.

    `clip_limit` is a multiple of the uniform bin height of one tile (OpenCV's `clipLimit`):
    no histogram bin may exceed it, the excess is spread over all bins, and each pixel is
    bilinearly interpolated between the lookup tables of the four nearest tiles. Written here so
    that OpenCV is not a dependency.
    """
    h, w = channel.shape
    pad_h, pad_w = (tiles - h % tiles, tiles - w % tiles) if h % tiles or w % tiles else (0, 0)
    padded = np.pad(channel, ((0, pad_h), (0, pad_w)), mode="reflect")
    th, tw = padded.shape[0] // tiles, padded.shape[1] // tiles
    area = th * tw
    limit = max(int(clip_limit * area / 256), 1)
    luts = np.empty((tiles, tiles, 256), dtype=np.float64)
    for i in range(tiles):
        for j in range(tiles):
            block = padded[i * th:(i + 1) * th, j * tw:(j + 1) * tw]
            hist = np.bincount(block.ravel(), minlength=256)
            excess = int(np.maximum(hist - limit, 0).sum())
            batch, rest = divmod(excess, 256)
            hist = np.minimum(hist, limit) + batch
            if rest:
                hist[np.arange(0, 256, max(256 // rest, 1))[:rest]] += 1
            luts[i, j] = np.clip(np.rint(np.cumsum(hist) * (255.0 / area)), 0, 255)

    def neighbours(n: int, tile: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        pos = np.arange(n) / tile - 0.5
        low = np.floor(pos).astype(int)
        return np.clip(low, 0, tiles - 1), np.clip(low + 1, 0, tiles - 1), pos - low

    y0, y1, wy = neighbours(h, th)
    x0, x1, wx = neighbours(w, tw)
    wy, wx = wy[:, None], wx[None, :]
    top = luts[y0[:, None], x0[None, :], channel] * (1 - wx) + luts[
        y0[:, None], x1[None, :], channel] * wx
    bottom = luts[y1[:, None], x0[None, :], channel] * (1 - wx) + luts[
        y1[:, None], x1[None, :], channel] * wx
    return np.clip(np.rint(top * (1 - wy) + bottom * wy), 0, 255).astype(np.uint8)


def enhance(img: Image.Image, cfg: PreprocessConfig) -> Image.Image:
    """Local contrast/brightness enhancement: CLAHE on the Lab lightness channel only.

    The a and b channels are not edited (out-of-gamut results are clipped, and a lighter pixel
    with the same a, b looks less saturated). Deterministic, per image, nothing fitted to the
    dataset. ``clahe_clip <= 0`` returns the image unchanged.

    ``clahe_method`` sets what `clahe_clip` means. ``skimage``: `equalize_adapthist`, clip limit
    on its 0-1 scale (0.02 is about 5 on OpenCV's scale); it also stretches lightness to the full
    range, which brightens dull photos as a whole. ``opencv``: `clahe_u8`, clip limit on
    OpenCV's scale, no global stretch.
    """
    if cfg.clahe_clip <= 0:
        return img.convert("RGB")
    from skimage import color, exposure  # lazy: training never needs them

    arr = np.asarray(img.convert("RGB"), dtype=np.float64) / 255.0
    lab = color.rgb2lab(arr)
    if cfg.clahe_method == "opencv":
        light = np.clip(np.rint(lab[..., 0] * 2.55), 0, 255).astype(np.uint8)
        # add only the change, so rounding L to 8 bits does not alter untouched pixels
        change = clahe_u8(light, cfg.clahe_clip, cfg.clahe_tiles).astype(np.float64) - light
        lab[..., 0] = np.clip(lab[..., 0] + change / 2.55, 0.0, 100.0)
    elif cfg.clahe_method == "skimage":
        h, w = lab.shape[:2]
        kernel = (max(8, h // cfg.clahe_tiles), max(8, w // cfg.clahe_tiles))
        lab[..., 0] = 100.0 * exposure.equalize_adapthist(
            lab[..., 0] / 100.0, kernel_size=kernel, clip_limit=cfg.clahe_clip)
    else:
        raise ValueError(f"clahe_method must be 'skimage' or 'opencv', got {cfg.clahe_method!r}")
    with warnings.catch_warnings():     # out-of-gamut Lab values are clipped on purpose
        warnings.simplefilter("ignore", UserWarning)
        out = np.clip(color.lab2rgb(lab), 0.0, 1.0)
    return Image.fromarray(np.rint(out * 255).astype(np.uint8))


def mask_stats(alpha: np.ndarray, cfg: PreprocessConfig) -> dict:
    """Coverage, border share and largest connected blob of a mask; applies the failure rules.

    ``border_share`` is the foreground share of the outermost ring of pixels: close to 1 means
    the mask runs along the whole frame, so the background was not removed even if the total
    coverage is below the limit. ``touches_all_sides`` (reported only) says whether each of the
    four edges has some foreground, which branch photos often do legitimately. Returns these with
    ``coverage``, ``largest_component``, ``status`` (``ok`` or ``fallback``) and ``reason``.
    """
    from scipy import ndimage

    fg = alpha > cfg.alpha_threshold
    coverage = float(fg.mean())
    if fg.any():
        labels, n = ndimage.label(fg, structure=np.ones((3, 3), dtype=bool))
        largest = float(np.bincount(labels.ravel())[1:].max() / fg.sum()) if n else 0.0
    else:
        largest, n = 0.0, 0
    sides = (fg[0], fg[-1], fg[:, 0], fg[:, -1])
    border = float(np.concatenate([fg[0], fg[-1], fg[1:-1, 0], fg[1:-1, -1]]).mean())
    reason = ""
    if coverage < cfg.min_coverage:
        reason = "coverage_low"
    elif coverage > cfg.max_coverage:
        reason = "coverage_high"
    elif border > cfg.max_border_share:
        reason = "all_borders"
    elif largest < cfg.min_largest_component:
        reason = "fragmented"
    return {"coverage": coverage, "largest_component": largest, "n_components": int(n),
            "border_share": border,
            "touches_all_sides": bool(all(side.any() for side in sides)),
            "status": "fallback" if reason else "ok", "reason": reason}


def green_pixels(img: Image.Image, cfg: PreprocessConfig) -> np.ndarray:
    """Boolean map of leaf-green pixels: HSV hue, saturation and value inside the configured
    limits. Shared by the mask repair and the green check."""
    hsv = np.asarray(img.convert("RGB").convert("HSV"), dtype=np.float32)
    hue = hsv[..., 0] * 360.0 / 255.0
    return ((hue >= cfg.green_hue_min) & (hue <= cfg.green_hue_max)
            & (hsv[..., 1] >= cfg.green_min_sat * 255) & (hsv[..., 2] >= cfg.green_min_val * 255))


def _small_holes(mask: np.ndarray, max_share: float) -> np.ndarray:
    """Pixels of the holes in `mask` whose size is at most `max_share` of the image."""
    from scipy import ndimage

    holes, n = ndimage.label(ndimage.binary_fill_holes(mask) & ~mask)
    if not n:
        return np.zeros_like(mask)
    small = np.bincount(holes.ravel()) <= max_share * mask.size
    small[0] = False                        # label 0 is everything that is not a hole
    return small[holes]


def _not_paper_coloured(img: Image.Image, mask: np.ndarray, holes: np.ndarray,
                        delta: float) -> np.ndarray:
    """`holes` without those whose colour matches the paper around the plant.

    The paper colour is the median Lab a, b of the pixels outside the mask and its holes. A hole
    whose median a, b lies within `delta` of it shows paper (a gap between leaves, shadowed or
    not, since lightness is ignored) and is left open; a different colour is something on the
    leaf, such as glare, and is filled. With under 1 % background the colour cannot be estimated
    and every hole is filled.
    """
    from scipy import ndimage
    from skimage import color

    background = ~(mask | holes)
    if not holes.any() or background.mean() < 0.01:
        return holes
    lab = color.rgb2lab(np.asarray(img.convert("RGB"), dtype=np.float64) / 255.0)
    paper = np.median(lab[background][::4, 1:], axis=0)
    labels, n = ndimage.label(holes)
    index = np.arange(1, n + 1)
    a = np.asarray(ndimage.median(lab[..., 1], labels, index))
    b = np.asarray(ndimage.median(lab[..., 2], labels, index))
    fill = np.r_[False, np.hypot(a - paper[0], b - paper[1]) > delta]
    return fill[labels]


def combined_mask(img: Image.Image, alpha: np.ndarray,
                  cfg: PreprocessConfig) -> tuple[np.ndarray, dict]:
    """Union of the network mask and the leaf-green colour mask, cleaned up, as a binary mask.

    Foreground = network alpha above `alpha_threshold` OR a leaf-green pixel (`green_pixels`,
    wherever it is). Then: closing (`close_px`), opening (`open_px`), removal of blobs smaller
    than `min_component` of the image, filling of holes up to `repair_max_hole`. The image edge is
    replicated during closing and opening, so leaves that leave the frame are not eaten away
    there. Returns a 0/255 mask and the shares of the image added to and removed from the network
    mask. Green objects in the background are included too: the coverage and border rules are the
    only protection against that.
    """
    from scipy import ndimage

    net = alpha > cfg.alpha_threshold
    green = green_pixels(img, cfg)
    square = np.ones((3, 3), dtype=bool)
    pad = max(cfg.close_px, cfg.open_px) + 1
    mask = np.pad(net | green, pad, mode="edge")
    if cfg.close_px > 0:
        mask = ndimage.binary_closing(mask, structure=square, iterations=cfg.close_px)
    if cfg.open_px > 0:
        mask = ndimage.binary_opening(mask, iterations=cfg.open_px)
    mask = mask[pad:-pad, pad:-pad]
    labels, n = ndimage.label(mask, structure=square)
    if n:
        big = np.bincount(labels.ravel()) >= cfg.min_component * mask.size
        big[0] = False
        mask = big[labels]
    filled = _small_holes(mask, cfg.repair_max_hole)
    if cfg.hole_paper_delta > 0:
        filled = _not_paper_coloured(img, mask, filled, cfg.hole_paper_delta)
    mask = mask | filled
    return np.where(mask, 255, 0).astype(np.uint8), {
        "added_green_share": float((mask & green & ~net).mean()),
        "filled_hole_share": float(filled.mean()),
        "removed_share": float((net & ~mask).mean())}


def build_mask(img: Image.Image, alpha: np.ndarray,
               cfg: PreprocessConfig) -> tuple[np.ndarray, dict]:
    """The final mask from the network's `alpha`, as `cfg.mask_mode` says.

    ``u2net``: the network mask; ``repair``: `repair_mask`; ``combined``: `combined_mask`. With
    `binary_mask` the result is hard (0 or 255 at `alpha_threshold`).
    """
    info = {"added_green_share": 0.0, "filled_hole_share": 0.0, "removed_share": 0.0}
    if cfg.mask_mode == "combined":
        alpha, info = combined_mask(img, alpha, cfg)
    elif cfg.mask_mode == "repair":
        alpha, added = repair_mask(img, alpha, cfg)
        info.update(added)
    elif cfg.mask_mode != "u2net":
        raise ValueError(f"mask_mode must be combined, repair or u2net, got {cfg.mask_mode!r}")
    if cfg.binary_mask:
        alpha = np.where(alpha > cfg.alpha_threshold, 255, 0).astype(np.uint8)
    return alpha, info


def repair_mask(img: Image.Image, alpha: np.ndarray,
                cfg: PreprocessConfig) -> tuple[np.ndarray, dict]:
    """Add back leaf parts the mask network cut off, then clean small holes.

    Leaf-green pixels that are connected (8-neighbourhood, through other leaf-green pixels) to
    the foreground become foreground. Afterwards holes of at most `repair_max_hole` of the image
    are filled; larger gaps (for example between leaflets) stay background. Returns the new
    alpha and the shares of the image added by each step. Added pixels are 255, and so are the
    old foreground pixels within `repair_rim` of them: otherwise the network's soft edge would
    stay as a half-transparent line inside the leaf, along the old cut. Other pixels keep their
    value. An empty mask is returned unchanged: there is nothing to grow from.
    """
    from scipy import ndimage

    fg = alpha > cfg.alpha_threshold
    if not fg.any():
        return alpha, {"added_green_share": 0.0, "filled_hole_share": 0.0}
    grown = ndimage.binary_propagation(
        fg, mask=fg | green_pixels(img, cfg), structure=np.ones((3, 3), dtype=bool))
    filled = _small_holes(grown, cfg.repair_max_hole)
    added = (grown | filled) & ~fg
    out = alpha.copy()
    out[added] = 255
    if added.any() and cfg.repair_rim > 0:
        out[fg & ndimage.binary_dilation(added, iterations=cfg.repair_rim)] = 255
    return out, {"added_green_share": float((grown & ~fg).mean()),
                 "filled_hole_share": float(filled.mean())}


def green_check(img: Image.Image, alpha: np.ndarray, cfg: PreprocessConfig) -> dict:
    """Does the mask keep the leaf-green pixels of the original?

    Leaf-green = HSV hue in [`green_hue_min`, `green_hue_max`] degrees, saturation and value above
    the configured minima. Returns ``{green_share, green_kept, green_lost}``: the share of the
    image that is green, the share of those pixels inside the mask, and whether the check fails
    (many green pixels, few of them kept). A mask that erased the leaf fails it even when its
    coverage looks plausible.
    """
    green = green_pixels(img, cfg)
    share = float(green.mean())
    kept = 1.0
    if green.any():
        kept = float((green & (alpha > cfg.alpha_threshold)).sum() / green.sum())
    return {"green_share": share, "green_kept": kept,
            "green_lost": bool(share >= cfg.green_min_share and kept < cfg.green_min_kept)}


def judge_mask(img: Image.Image, alpha: np.ndarray, cfg: PreprocessConfig) -> dict:
    """All failure rules for a mask: `mask_stats`, then the green check.

    Returns the statistics with ``status`` ``ok`` or ``fallback`` and the first failing rule in
    ``reason``.
    """
    info = mask_stats(alpha, cfg)
    info.update(green_check(img, alpha, cfg))
    if info["status"] == "ok" and info["green_lost"]:
        info.update(status="fallback", reason="green_lost")
    return info


def composite(img: Image.Image, alpha: np.ndarray, fill: tuple[int, int, int]) -> Image.Image:
    """Place the leaf on a constant `fill` background, weighted by `alpha` (0-255)."""
    a = (alpha.astype(np.float32) / 255.0)[..., None]
    rgb = np.asarray(img.convert("RGB"), dtype=np.float32)
    bg = np.array(fill, dtype=np.float32)
    return Image.fromarray(np.rint(a * rgb + (1 - a) * bg).astype(np.uint8))


def crop_box(alpha: np.ndarray, cfg: PreprocessConfig) -> tuple[int, int, int, int] | None:
    """(left, top, right, bottom) around the main pieces of the mask, with a margin.

    Main pieces are the connected blobs of at least `crop_piece_share` of the largest one, so a
    stray speck does not stretch the box. `crop_margin` times the box's longer side is added on
    each side and the box is clipped to the frame. Returns None for an empty mask.
    """
    from scipy import ndimage

    labels, n = ndimage.label(alpha > cfg.alpha_threshold, structure=np.ones((3, 3), dtype=bool))
    if not n:
        return None
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0                                    # background
    main = (sizes >= cfg.crop_piece_share * sizes.max()) & (sizes > 0)
    rows, cols = np.nonzero(main[labels])
    left, right = int(cols.min()), int(cols.max()) + 1
    top, bottom = int(rows.min()), int(rows.max()) + 1
    pad = round(cfg.crop_margin * max(right - left, bottom - top))
    height, width = alpha.shape
    return (max(0, left - pad), max(0, top - pad),
            min(width, right + pad), min(height, bottom + pad))


def _cut_out(full: Image.Image, small: Image.Image, alpha: np.ndarray,
             cfg: PreprocessConfig) -> tuple[Image.Image, dict]:
    """Enhance, composite and crop an accepted image, using original pixels for small leaves.

    The mask was made on `small`. If its crop box has fewer than `size` pixels on its longer side
    there, the frame is taken again from `full` at a larger scale (never above the original), so
    the leaf is not blown up from the shrunk copy. Enhancement runs on the whole frame before the
    crop, so its tiles stay the same relative to the photo.
    """
    box = crop_box(alpha, cfg) if cfg.crop_to_leaf else None
    if box is None:
        box = (0, 0, *small.size)
    to_full = full.width / small.width
    long_full = max(box[2] - box[0], box[3] - box[1]) * to_full
    scale = min(1.0, cfg.size / long_full)          # relative to the original
    work, mask = small, alpha
    if scale > small.width / full.width:
        size = (round(full.width * scale), round(full.height * scale))
        work = full if size == full.size else full.resize(size, Image.Resampling.BICUBIC)
        mask = np.asarray(Image.fromarray(alpha).resize(size, Image.Resampling.BILINEAR))
        if cfg.binary_mask:
            mask = np.where(mask > cfg.alpha_threshold, 255, 0).astype(np.uint8)
    sx, sy = work.width / small.width, work.height / small.height
    region = (int(box[0] * sx), int(box[1] * sy),
              min(work.width, round(box[2] * sx)), min(work.height, round(box[3] * sy)))
    out = composite(enhance(work, cfg), mask, cfg.fill).crop(region)
    share = (box[2] - box[0]) * (box[3] - box[1]) / (small.width * small.height)
    return out, {"crop_share": float(share), "out_scale": float(cfg.size / max(out.size))}


def raw_image(img: Image.Image, cfg: PreprocessConfig) -> Image.Image:
    """The `raw` variant: EXIF orientation, then letterbox to `cfg.size`; nothing else."""
    return letterbox(ImageOps.exif_transpose(img), cfg.size, cfg.fill)


def preprocess_image(img: Image.Image, mask_fn: MaskFn,
                     cfg: PreprocessConfig) -> tuple[Image.Image, dict]:
    """The full pipeline used for the `pre` variant and, in Phase 5, for user photos.

    EXIF orientation -> shrink to `max_side` -> background mask (`mask_fn`) -> final mask
    (`build_mask`) -> CLAHE enhancement -> leaf composited on the constant fill -> crop to the
    leaf (`crop_box`) -> letterbox to `cfg.size`. If the final mask fails the rules in
    `mask_stats` or the green check (`green_check`), the enhanced image is used without the mask
    and without the crop (status ``fallback``), so no image is ever dropped. Returns the image and
    the mask statistics, with ``crop_share`` (crop box / frame) and ``out_scale`` (above 1 = the
    cut-out was enlarged to reach `size`).
    """
    full = ImageOps.exif_transpose(img).convert("RGB")
    small = limit_side(full, cfg.max_side)
    alpha = mask_fn(small)
    alpha, extra = build_mask(small, alpha, cfg)
    info = {**judge_mask(small, alpha, cfg), **extra}
    if info["status"] == "ok":
        out, crop = _cut_out(full, small, alpha, cfg)
    else:
        out = enhance(small, cfg)
        crop = {"crop_share": 1.0, "out_scale": cfg.size / max(out.size)}
    return letterbox(out, cfg.size, cfg.fill), {**info, **crop}


def rembg_mask_fn(model: str = "u2net") -> MaskFn:
    """Mask function backed by rembg (CPU). Heavy import happens here, on first use."""
    from rembg import new_session, remove

    session = new_session(model, providers=["CPUExecutionProvider"])

    def mask(img: Image.Image) -> np.ndarray:
        return np.asarray(remove(img, session=session, only_mask=True), dtype=np.uint8)

    return mask

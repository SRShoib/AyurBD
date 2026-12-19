"""Balanced offline augmentation of the train split (Phase 3.3).

`plan` only counts: for each target it shows, per class, how many augmented images would be made
or how many originals would be left out. `generate` builds the balanced train set from the `pre`
images of the train split: large classes keep `target` originals spread over near-duplicate groups
and source datasets, small classes keep all of them and get copies spread evenly over them. Each
copy applies 2-3 randomly chosen techniques out of 8. Images whose background removal failed
(status `fallback`) are kept as originals but never copied. Only train rows are ever read.

    python -m ml.tools.augment plan --targets 800 1000 1500
    python -m ml.tools.augment generate --workers 4

A derived protocol gets its own set from its own split file:

    python -m ml.tools.augment generate --split <dir>/split.csv --out-root <dir> \\
        --pre-root data/processed
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

from ayurleaf.data import load_split
from ayurleaf.preprocess import PreprocessConfig

TECHNIQUES = ("flip", "rotation", "shear", "zoom_crop", "brightness_contrast", "colour_jitter",
              "noise", "blur")
"""The 8 techniques, in the order they are applied."""
GRID_SPECIES = ("Mikania micrantha", "Eclipta prostrata", "Moringa oleifera",
                "Azadirachta indica", "Cymbopogon citratus")


@dataclass(frozen=True)
class AugmentConfig:
    """Fixed augmentation parameters (see `ml/configs/augment.yaml`)."""

    target: int = 1000
    seed: int = 0
    min_techniques: int = 2
    max_techniques: int = 3
    rotation_deg: float = 30.0
    zoom_min: float = 0.85
    zoom_max: float = 1.25
    crop_shift: float = 0.10        # zoom_crop: largest shift of the view, share of the side
    shear_deg: float = 12.0
    brightness: float = 0.20        # factor drawn from 1 +- this
    contrast: float = 0.20
    saturation: float = 0.20
    hue_deg: float = 7.0            # small: hue carries species information
    noise_min: float = 3.0          # standard deviation on the 0-255 scale
    noise_max: float = 10.0
    blur_min: float = 0.5           # Gaussian sigma in pixels of the 512 image
    blur_max: float = 1.5
    background_tolerance: int = 8   # pixels this close to the fill colour count as background

    @classmethod
    def from_yaml(cls, path: str | Path) -> AugmentConfig:
        """Load the parameters; unknown keys are an error."""
        return cls(**yaml.safe_load(Path(path).read_text(encoding="utf-8")))


def _seed(*parts: object) -> int:
    """A stable 64-bit seed from its parts (does not depend on processing order)."""
    text = "|".join(map(str, parts))
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "little")


def class_counts(train: pd.DataFrame) -> pd.DataFrame:
    """Per species: train originals, near-duplicate groups and source datasets."""
    g = train.groupby("species")
    return pd.DataFrame({"originals": g.size(), "groups": g["group"].nunique(),
                         "sources": g["source"].nunique()}).sort_index()


def plan_table(counts: pd.DataFrame, targets: list[int]) -> pd.DataFrame:
    """One row per species and target.

    ``generated`` augmented images are needed when the class has fewer originals than the target;
    ``dropped`` originals are left out when it has more. ``per_original`` is generated images per
    kept original.
    """
    rows = []
    for target in targets:
        if target < 1:
            raise ValueError(f"target must be positive, got {target}")
        for species, c in counts.iterrows():
            kept = min(int(c["originals"]), target)
            rows.append({"species": species, **c.to_dict(), "target": target, "kept": kept,
                         "generated": target - kept, "dropped": int(c["originals"]) - kept,
                         "per_original": (target - kept) / kept})
    return pd.DataFrame(rows)


def to_markdown(table: pd.DataFrame) -> str:
    """A compact table: one row per species, one column per target, totals at the end.

    A cell is either ``+N (m x)`` (N augmented images, m per original) or ``drop N``.
    """
    targets = list(table["target"].drop_duplicates())
    head = ["species", "train originals", "groups", "sources", *(f"target {t:,}" for t in targets)]
    lines = ["| " + " | ".join(head) + " |", "|---" * len(head) + "|"]
    for species, g in table.groupby("species", sort=True):
        cells = []
        for t in targets:
            r = g[g["target"] == t].iloc[0]
            cells.append(f"drop {r['dropped']:,}" if r["dropped"]
                         else f"+{r['generated']:,} ({r['per_original']:.1f}x)")
        first = g.iloc[0]
        lines.append(f"| {species} | {first['originals']:,} | {first['groups']:,} | "
                     f"{first['sources']} | " + " | ".join(cells) + " |")
    one = table[table["target"] == targets[0]]
    totals = [table[table["target"] == t][["kept", "generated", "dropped"]].sum() for t in targets]
    for label, column in (("originals kept", "kept"), ("augmented", "generated"),
                          ("originals dropped", "dropped"), ("train set size", None)):
        values = [f"{int(s['kept'] + s['generated'] if column is None else s[column]):,}"
                  for s in totals]
        total = f"{int(one['originals'].sum()):,}" if column == "kept" else ""
        lines.append(f"| **{label}** | {total} |  |  | " + " | ".join(values) + " |")
    return "\n".join(lines) + "\n"


def select_originals(g: pd.DataFrame, target: int, seed: int) -> pd.DataFrame:
    """At most `target` rows of one class, spread over near-duplicate groups and sources.

    Every group gives one image before any group gives a second one; within such a round the
    source datasets take turns, so a cut-off round stays balanced between them.
    """
    g = g.sort_values("path")
    if len(g) <= target:
        return g
    rng = np.random.default_rng(seed)
    g = g.iloc[rng.permutation(len(g))]
    rounds = g.groupby("group").cumcount()
    turn = g.assign(_round=rounds).groupby(["_round", "source"]).cumcount()
    order = {s: i for i, s in enumerate(rng.permutation(sorted(g["source"].unique())))}
    keys = g.assign(_round=rounds, _turn=turn, _source=g["source"].map(order))
    keys = keys.sort_values(["_round", "_turn", "_source"], kind="stable")
    return keys.head(target)[list(g.columns)].sort_values("path")


def copies_per_original(n: int, total: int, seed: int) -> np.ndarray:
    """`total` copies over `n` originals, as evenly as possible (counts differ by at most 1)."""
    counts = np.full(n, total // n)
    counts[np.random.default_rng(seed).permutation(n)[: total % n]] += 1
    return counts


def _background(img: Image.Image, fill: tuple[int, int, int], tolerance: int) -> np.ndarray:
    """Pixels of the flat fill colour; single near-fill pixels inside a leaf are not counted."""
    from scipy import ndimage

    near = np.abs(np.asarray(img, dtype=np.int16) - np.array(fill)).max(axis=-1) <= tolerance
    pad = 2                       # repeat the edge, so the frame is judged like any other pixel
    opened = ndimage.binary_opening(np.pad(near, pad, mode="edge"), iterations=1)
    return opened[pad:-pad, pad:-pad]


def _inverse_affine(size: tuple[int, int], angle: float, shear: tuple[float, float], zoom: float,
                    shift: tuple[float, float]) -> tuple[float, ...]:
    """PIL's output-to-input coefficients for rotate, shear, zoom and shift about the centre."""
    cx, cy = size[0] / 2, size[1] / 2
    a = np.radians(angle)
    forward = (np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
               @ np.array([[1.0, np.tan(np.radians(shear[0]))],
                           [np.tan(np.radians(shear[1])), 1.0]]) * zoom)
    inverse = np.linalg.inv(forward)
    offset = np.array([cx, cy]) - inverse @ np.array([cx + shift[0], cy + shift[1]])
    return (*inverse[0], offset[0], *inverse[1], offset[1])


def augment_image(img: Image.Image, cfg: AugmentConfig, fill: tuple[int, int, int],
                  seed: int) -> tuple[Image.Image, list[str]]:
    """One augmented copy of a preprocessed image, and the techniques it used.

    Geometric changes come first (uncovered areas get `fill`), then brightness, colour and noise
    on the leaf only: the flat background is set back to `fill`, so it looks the same as in the
    validation and test images. Blur is last.
    """
    rng = np.random.default_rng(seed)
    count = int(rng.integers(cfg.min_techniques, cfg.max_techniques + 1))
    used = [TECHNIQUES[i] for i in sorted(rng.choice(len(TECHNIQUES), count, replace=False))]
    out = img.convert("RGB")
    background = Image.fromarray(_background(out, fill, cfg.background_tolerance))
    if "flip" in used:
        axes = [Image.Transpose.FLIP_LEFT_RIGHT, Image.Transpose.FLIP_TOP_BOTTOM]
        for axis in ([axes[0]], [axes[1]], axes)[int(rng.integers(3))]:
            out, background = out.transpose(axis), background.transpose(axis)
    if {"rotation", "shear", "zoom_crop"} & set(used):
        angle = rng.uniform(-cfg.rotation_deg, cfg.rotation_deg) if "rotation" in used else 0.0
        shear = [0.0, 0.0]
        if "shear" in used:
            shear[int(rng.integers(2))] = rng.uniform(-cfg.shear_deg, cfg.shear_deg)
        zoom, shift = 1.0, (0.0, 0.0)
        if "zoom_crop" in used:
            zoom = rng.uniform(cfg.zoom_min, cfg.zoom_max)
            shift = tuple(rng.uniform(-cfg.crop_shift, cfg.crop_shift, 2) * np.array(out.size))
        data = _inverse_affine(out.size, angle, tuple(shear), zoom, shift)
        out = out.transform(out.size, Image.Transform.AFFINE, data, Image.Resampling.BICUBIC,
                            fillcolor=fill)
        background = background.transform(out.size, Image.Transform.AFFINE, data,
                                          Image.Resampling.NEAREST, fillcolor=1)
    photometric = {"brightness_contrast", "colour_jitter", "noise"} & set(used)
    if "brightness_contrast" in used:
        out = ImageEnhance.Brightness(out).enhance(rng.uniform(1 - cfg.brightness,
                                                               1 + cfg.brightness))
        out = ImageEnhance.Contrast(out).enhance(rng.uniform(1 - cfg.contrast, 1 + cfg.contrast))
    if "colour_jitter" in used:
        out = ImageEnhance.Color(out).enhance(rng.uniform(1 - cfg.saturation,
                                                          1 + cfg.saturation))
        hsv = np.array(out.convert("HSV"))
        step = int(round(rng.uniform(-cfg.hue_deg, cfg.hue_deg) * 255 / 360))
        hsv[..., 0] = (hsv[..., 0].astype(np.int16) + step) % 256
        out = Image.fromarray(hsv, "HSV").convert("RGB")
    if photometric:
        arr = np.array(out, dtype=np.float32)
        if "noise" in used:
            arr += rng.normal(0.0, rng.uniform(cfg.noise_min, cfg.noise_max), arr.shape)
        arr = np.clip(np.rint(arr), 0, 255).astype(np.uint8)
        arr[np.asarray(background, dtype=bool)] = fill
        out = Image.fromarray(arr)
    if "blur" in used:
        out = out.filter(ImageFilter.GaussianBlur(rng.uniform(cfg.blur_min, cfg.blur_max)))
    return out, used


def build_manifest(train: pd.DataFrame, pre_paths: dict[str, str], cfg: AugmentConfig,
                   pre_root: str, aug_root: str,
                   no_copies: frozenset[str] = frozenset()) -> pd.DataFrame:
    """The balanced train set as rows (no images are made here).

    `train` holds the train rows of the split (`path` = raw path); `pre_paths` maps a raw path to
    its preprocessed image. Raw paths in `no_copies` are never used as parents; the class's other
    originals get their copies. Columns: `path, src_path, species, source, group, kind, aug_seed`.
    """
    rows = []
    for species, g in train.groupby("species", sort=True):
        kept = select_originals(g, cfg.target, _seed(cfg.seed, "select", species))
        extra = cfg.target - len(kept)
        parents = [p for p in kept["path"] if p not in no_copies]
        if extra and not parents:
            raise ValueError(f"{species} needs copies but has no image that may be copied")
        copies = dict(zip(parents, copies_per_original(
            len(parents), extra, _seed(cfg.seed, "copies", species)) if parents else [],
            strict=True))
        for r in kept.itertuples():
            base = {"src_path": r.path, "species": species, "source": r.source, "group": r.group}
            pre = pre_paths[r.path]
            rows.append({"path": pre, **base, "kind": "original", "aug_seed": ""})
            rel = Path(pre).relative_to(pre_root)
            for k in range(1, int(copies.get(r.path, 0)) + 1):
                path = (Path(aug_root) / rel.with_name(f"{rel.stem}__aug{k:03d}.jpg")).as_posix()
                rows.append({"path": path, **base, "kind": "generated",
                             "aug_seed": str(_seed(cfg.seed, r.path, k))})
    out = pd.DataFrame(rows).sort_values("path").reset_index(drop=True)
    if out["path"].str.lower().duplicated().any():
        raise ValueError("two rows of the augmented set share a file path")
    return out


def _make_copy(job: tuple) -> str:
    source, target, seed, cfg, fill = job
    with Image.open(source) as im:
        out, used = augment_image(im, cfg, fill, seed)
    Path(target).parent.mkdir(parents=True, exist_ok=True)
    out.save(target, format="JPEG", quality=95)
    return ";".join(used)


def generate(train: pd.DataFrame, pre_paths: dict[str, str], cfg: AugmentConfig,
             fill: tuple[int, int, int], root: Path, out_root: str, workers: int = 1,
             no_copies: frozenset[str] = frozenset(),
             pre_root: str | None = None) -> pd.DataFrame:
    """Write every augmented image and return the manifest of the balanced train set.

    Images go to `<out_root>/augmented`; `pre_root` is the folder that holds `preprocessed/`
    (default `out_root`).
    """
    manifest = build_manifest(train, pre_paths, cfg, f"{pre_root or out_root}/preprocessed",
                              f"{out_root}/augmented", no_copies)
    made = manifest["kind"] == "generated"
    jobs = [(root / pre_paths[r.src_path], root / r.path, int(r.aug_seed), cfg, fill)
            for r in manifest[made].itertuples()]
    if workers <= 1:
        used = [_make_copy(j) for j in jobs]
    else:
        with ProcessPoolExecutor(workers) as pool:
            used = list(pool.map(_make_copy, jobs, chunksize=32))
    manifest["techniques"] = ""
    manifest.loc[made, "techniques"] = used
    return manifest


def sample_grid(manifest: pd.DataFrame, cfg: AugmentConfig, fill: tuple[int, int, int],
                root: Path, out_dir: Path, species: tuple[str, ...] = GRID_SPECIES,
                rows: int = 5, copies: int = 5, side: int = 256,
                no_copies: frozenset[str] = frozenset()) -> None:
    """Per species a sheet of `rows` originals, each with `copies` copies, and an index page.

    Copies of the train set are used first. An original with fewer of them (large classes get 0
    or 1) is filled up with preview copies from the same function, outlined in red: they are
    not in the train set.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    page = []
    for name in species:
        g = manifest[manifest["species"] == name]
        if g.empty:
            continue
        per = g[g["kind"] == "generated"].groupby("src_path").size()
        originals = g[g["kind"] == "original"].set_index("src_path")
        originals = originals.assign(n=per.reindex(originals.index, fill_value=0))
        originals = originals[~originals.index.isin(no_copies)]
        picked = originals.sample(min(rows, len(originals)), random_state=cfg.seed)
        picked = picked.sort_values("n", ascending=False, kind="stable")
        sheet = Image.new("RGB", (side * (copies + 1), (side + 16) * len(picked)), "white")
        draw = ImageDraw.Draw(sheet)
        for y, (src, r) in enumerate(picked.iterrows()):
            top = y * (side + 16)
            real = g[(g["src_path"] == src) & (g["kind"] == "generated")].head(copies)
            with Image.open(root / r["path"]) as im:
                original = im.convert("RGB")
            cells = [(original, "original", False)]
            for c in real.itertuples():
                with Image.open(root / c.path) as im:
                    cells.append((im.convert("RGB"), c.techniques, False))
            for k in range(copies - len(real)):
                img, used = augment_image(original, cfg, fill, _seed(cfg.seed, "preview", src, k))
                cells.append((img, ";".join(used), True))
            for x, (img, label, preview) in enumerate(cells):
                sheet.paste(img.resize((side, side), Image.Resampling.LANCZOS), (x * side, top))
                if preview:
                    draw.rectangle([x * side, top, (x + 1) * side - 1, top + side - 1],
                                   outline=(200, 0, 0), width=3)
                draw.text((x * side + 3, top + side + 2), label.replace("brightness_", "bright_"),
                          fill="black")
        file = f"{name.replace(' ', '_')}.jpg"
        sheet.save(out_dir / file, quality=90)
        counts = g["kind"].value_counts()
        page.append(f"<h3>{html.escape(name)}: {counts.get('original', 0)} originals kept, "
                    f"{counts.get('generated', 0)} copies in the train set</h3>"
                    f"<img src='{file}' style='max-width:100%'>")
    (out_dir / "index.html").write_text(
        "<!doctype html><meta charset='utf-8'><title>Augmented samples</title>"
        "<body style='font-family:system-ui;margin:16px'><p>Left column: original. Red outline: "
        "preview copy, made for this page only and not in the train set.</p>" + "".join(page),
        encoding="utf-8")


def _run_generate(a: argparse.Namespace, train: pd.DataFrame) -> None:
    cfg = AugmentConfig.from_yaml(a.config)
    fill = PreprocessConfig.from_yaml(a.preprocess_config).fill
    root, out = Path(a.root), Path(a.root) / a.out_root
    pre_dir = root / (a.pre_root or a.out_root)
    out.mkdir(parents=True, exist_ok=True)
    for name in ("augmented_manifest.csv", "augmented_meta.json"):
        (out / name).unlink(missing_ok=True)              # never leave a stale manifest
    pre = pd.read_csv(pre_dir / "preprocessed_manifest.csv")
    pre_paths = dict(zip(pre["src_path"], pre["path"], strict=True))
    start = time.time()
    no_copies = frozenset(pre.loc[pre["status"] == "fallback", "src_path"])
    manifest = generate(train, pre_paths, cfg, fill, root, a.out_root, a.workers, no_copies,
                        a.pre_root)
    manifest.to_csv(out / "augmented_manifest.csv", index=False)
    on_disk = sum(1 for _ in (out / "augmented").rglob("*.jpg"))
    made = int((manifest["kind"] == "generated").sum())
    meta = {"config": asdict(cfg), "fill": fill, "rows": len(manifest), "generated": made,
            "files_on_disk": on_disk,
            "not_copied_fallbacks": int(train["path"].isin(no_copies).sum()),
            "split_sha256": hashlib.sha256(Path(a.split).read_bytes()).hexdigest(),
            "preprocessed_manifest_sha256": hashlib.sha256(
                (pre_dir / "preprocessed_manifest.csv").read_bytes()).hexdigest(),
            "augment_py_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "libraries": {n: metadata.version(n) for n in ("pillow", "numpy", "scipy")},
            "written": time.strftime("%Y-%m-%d %H:%M:%S")}
    (out / "augmented_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    sample_grid(manifest, cfg, fill, root, out / "report" / "augment_grid",
                no_copies=no_copies)
    print(f"{len(manifest)} train images ({made} generated) in {time.time() - start:.0f} s")
    if on_disk != made:
        print(f"WARNING: {on_disk} files under {out / 'augmented'}, {made} in the manifest")


def main(argv: list[str] | None = None) -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("command", choices=["plan", "generate"])
    ap.add_argument("--split", default="data/processed/split.csv")
    ap.add_argument("--targets", type=int, nargs="+", default=[800, 1000, 1500])
    ap.add_argument("--out", default="data/processed/report/augment_plan.md")
    ap.add_argument("--config", default="ml/configs/augment.yaml")
    ap.add_argument("--preprocess-config", default="ml/configs/preprocess.yaml")
    ap.add_argument("--root", default=".")
    ap.add_argument("--out-root", default="data/processed")
    ap.add_argument("--pre-root", default=None,
                    help="folder with preprocessed_manifest.csv (default: --out-root)")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(argv)

    train = load_split(a.split, names=("train",))["train"]
    if a.command == "generate" and "protocol" in train.columns \
            and Path(a.out_root) == Path(ap.get_default("out_root")):
        ap.error("this split file is a derived protocol: give it its own --out-root, so that "
                 "the augmented set of the main split is not replaced")
    if a.command == "generate":
        _run_generate(a, train)
        return
    table = plan_table(class_counts(train), a.targets)
    text = to_markdown(table)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("# Augmentation plan (train split only, nothing generated)\n\n" + text,
                   encoding="utf-8")
    table.to_csv(out.with_suffix(".csv"), index=False)
    print(text)
    print(f"-> {out}")


if __name__ == "__main__":
    main()

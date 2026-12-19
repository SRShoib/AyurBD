"""Background shortcut check on the test set: inference only, added after seeing test results.

Every finished model sees each test image in seven versions, in two geometries.

The `pre` geometry (crop to the leaf, CLAHE), what the `pre` and `aug` models were trained on:

* `cutout`: the normal test image (must reproduce the run's stored predictions);
* `crop_background`: the same crop with the original background put back;
* `crop_leaf_greyed`: the same crop with the leaf filled grey.

The `raw` geometry (the whole photo), what the `raw` models were trained on:

* `original`: the photo, their normal test image;
* `leaf_only`: background filled grey;
* `background_only`: leaf filled grey (its outline stays visible);
* `box_removed`: the leaf's bounding box filled grey (no outline; box size and place remain).

"Grey" is the padding colour of the preprocessing (ImageNet mean). The preprocessing saved no
mask files, so `masks` makes them again with the same network and config. `run` refuses them
unless coverage, status and crop share equal the preprocessing manifest and every `pre` test
image can be rebuilt from them pixel for pixel. Greyed leaf regions are widened by `DILATE_PX`
to hide the leaf's fringe. Model-free references show what chance and class or dataset
frequencies give.

    python -m ml.tools.shortcut_check masks --workers 4     # CPU
    python -m ml.tools.shortcut_check run                   # GPU
"""
from __future__ import annotations

import argparse
import io
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from scipy import ndimage
from sklearn.metrics import accuracy_score, f1_score, recall_score
from torch.utils.data import DataLoader, Dataset

import ayurleaf.preprocess as pp
from ayurleaf.config import Config
from ayurleaf.data import file_sha256
from ayurleaf.preprocess import (
    PreprocessConfig,
    build_mask,
    composite,
    crop_box,
    judge_mask,
    letterbox,
    limit_side,
    rembg_mask_fn,
)
from ayurleaf.train import get_splits
from ml.tools.infer_time import from_run
from ml.tools.make_tables import load_runs
from ml.tools.preprocess_images import JPEG_QUALITY

CONDITIONS = ("cutout", "crop_background", "crop_leaf_greyed",
              "original", "leaf_only", "background_only", "box_removed")
REMOVAL = ("crop_leaf_greyed", "background_only", "box_removed")
"""The versions without the leaf: the ones a background shortcut would show in."""
DILATE_PX = 5
"""Widening of the greyed leaf, in pixels of the 512 image (about 1 %). Fixed before scoring."""
VISIBLE_MIN = 0.20
"""Second reading of the `REMOVAL` versions: only images with at least this share of the picture
still visible. Fixed before scoring."""
IMG_SIZE = 224
BOX = ("box_left", "box_top", "box_right", "box_bottom")
MASK_DIR = Path("data/processed/shortcut")

_WORKER: dict = {}


# ---- masks ------------------------------------------------------------------------------

def mask_record(img: Image.Image, mask_fn, cfg: PreprocessConfig) -> tuple[np.ndarray, dict]:
    """The preprocessing mask of one photo and what is needed to use and to verify it.

    Repeats the steps of `preprocess_image` up to the crop. The stored box is the tight box of
    the main mask pieces (no margin), as shares of the frame.
    """
    full = ImageOps.exif_transpose(img).convert("RGB")
    small = limit_side(full, cfg.max_side)
    alpha, _ = build_mask(small, mask_fn(small), cfg)
    info = judge_mask(small, alpha, cfg)
    share = 1.0
    crop = crop_box(alpha, cfg) if info["status"] == "ok" and cfg.crop_to_leaf else None
    if crop is not None:
        share = (crop[2] - crop[0]) * (crop[3] - crop[1]) / (small.width * small.height)
    tight = crop_box(alpha, replace(cfg, crop_margin=0.0)) or (0, 0, *small.size)
    scale = (small.width, small.height, small.width, small.height)
    return alpha, {"width": full.width, "height": full.height, "status": info["status"],
                   "coverage": info["coverage"], "crop_share": float(share),
                   **{k: v / s for k, v, s in zip(BOX, tight, scale, strict=True)}}


def _init_worker(model: str, threads: int) -> None:
    os.environ["OMP_NUM_THREADS"] = str(threads)     # read by rembg for its onnxruntime session
    _WORKER["mask_fn"] = rembg_mask_fn(model)


def _mask_job(job: tuple[str, str, PreprocessConfig]) -> dict:
    src, dest, cfg = job
    with Image.open(src) as im:
        im.load()
        alpha, record = mask_record(im, _WORKER["mask_fn"], cfg)
    Path(dest).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(alpha).save(dest, format="PNG")
    return {"src_path": src, "mask": dest, **record}


def verify_masks(index: pd.DataFrame, manifest: pd.DataFrame) -> dict[str, int]:
    """How many regenerated masks differ from what the preprocessing recorded."""
    both = index.merge(manifest[["src_path", "status", "coverage", "crop_share"]],
                       on="src_path", suffixes=("", "_saved"), validate="one_to_one")
    if len(both) != len(index):
        raise ValueError("some test images are not in the preprocessing manifest")
    return {"images": len(both),
            "status_differs": int((both["status"] != both["status_saved"]).sum()),
            "coverage_differs": int(((both["coverage"] - both["coverage_saved"]).abs()
                                     > 1e-9).sum()),
            "crop_share_differs": int(((both["crop_share"] - both["crop_share_saved"]).abs()
                                       > 1e-9).sum())}


def make_masks(test: pd.DataFrame, cfg: PreprocessConfig, out: Path, workers: int) -> pd.DataFrame:
    """Write one mask PNG per test image and return the index."""
    jobs = [(s, (out / "masks" / Path(s).relative_to("data/raw")).as_posix() + ".png", cfg)
            for s in test["src_path"]]
    done, start = {}, time.time()
    threads = max(1, (os.cpu_count() or 4) // workers)
    with ProcessPoolExecutor(workers, initializer=_init_worker,
                             initargs=(cfg.mask_model, threads)) as pool:
        for i, fut in enumerate(as_completed([pool.submit(_mask_job, j) for j in jobs]), 1):
            record = fut.result()
            done[record["src_path"]] = record
            if i % 200 == 0:
                left = (time.time() - start) / i * (len(jobs) - i)
                print(f"  {i}/{len(jobs)} masks, about {left / 60:.0f} min left", flush=True)
    return pd.DataFrame([done[s] for s in test["src_path"]])


# ---- conditions -------------------------------------------------------------------------

def letterbox_geometry(width: int, height: int, size: int) -> tuple[int, int, int, int]:
    """(new width, new height, left, top) of `letterbox` for a `width` x `height` image."""
    scale = size / max(width, height)
    new_w, new_h = max(1, round(width * scale)), max(1, round(height * scale))
    return new_w, new_h, (size - new_w) // 2, (size - new_h) // 2


def place_mask(mask: Image.Image, width: int, height: int, size: int) -> np.ndarray:
    """Boolean mask placed as `letterbox` places a `width` x `height` image."""
    new_w, new_h, left, top = letterbox_geometry(width, height, size)
    out = np.zeros((size, size), dtype=bool)
    resized = mask.resize((new_w, new_h), Image.Resampling.BILINEAR)
    out[top:top + new_h, left:left + new_w] = np.asarray(resized) > 127
    return out


def regions(mask: Image.Image, row: dict, size: int) -> tuple[np.ndarray, np.ndarray]:
    """(leaf pixels, tight box pixels) of the mask, placed as the photo is in the `raw512` image."""
    new_w, new_h, left, top = letterbox_geometry(row["width"], row["height"], size)
    leaf = place_mask(mask, row["width"], row["height"], size)
    box = np.zeros_like(leaf)
    x0, x1 = (left + round(row[k] * new_w) for k in ("box_left", "box_right"))
    y0, y1 = (top + round(row[k] * new_h) for k in ("box_top", "box_bottom"))
    box[y0:y1, x0:x1] = True
    return leaf, box


def widened(where: np.ndarray, dilate: int = DILATE_PX) -> np.ndarray:
    """`where` grown by `dilate` pixels in every direction, diagonals included."""
    if not dilate:
        return where
    return ndimage.binary_dilation(where, structure=np.ones((3, 3)), iterations=dilate)


def greyed(image: Image.Image, where: np.ndarray, fill: tuple[int, int, int]) -> Image.Image:
    """`image` with the pixels in `where` set to `fill`."""
    out = np.asarray(image.convert("RGB")).copy()
    out[where] = fill
    return Image.fromarray(out)


def removed_variants(photo: Image.Image, leaf: np.ndarray, box: np.ndarray,
                     fill: tuple[int, int, int], dilate: int = DILATE_PX) -> dict:
    """`leaf_only`, `background_only` and `box_removed` of a square original photo."""
    return {"leaf_only": greyed(photo, ~leaf, fill),
            "background_only": greyed(photo, widened(leaf, dilate), fill),
            "box_removed": greyed(photo, widened(leaf | box, dilate), fill)}


def visible_share(removed: np.ndarray, width: int, height: int, size: int) -> float:
    """Share of the picture (padding excluded) not in `removed`."""
    new_w, new_h, left, top = letterbox_geometry(width, height, size)
    return float(1 - removed[top:top + new_h, left:left + new_w].mean())


def as_saved(image: Image.Image) -> Image.Image:
    """The image after the same JPEG round trip as the preprocessed files."""
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=JPEG_QUALITY)
    buffer.seek(0)
    with Image.open(buffer) as im:
        return im.convert("RGB")


def _cut_with(full, small, alpha, cfg: PreprocessConfig, paint) -> Image.Image:
    """The preprocessing's own enhance-and-crop step, with `paint` in place of the compositing.

    Reusing it (rather than copying it) keeps the crop and the scale exactly those of the `pre`
    images; `ayurleaf` itself is not changed.
    """
    original = pp.composite
    pp.composite = paint
    try:
        return pp._cut_out(full, small, alpha, cfg)[0]
    finally:
        pp.composite = original


def crop_versions(full: Image.Image, alpha: np.ndarray, cfg: PreprocessConfig,
                  dilate: int = DILATE_PX) -> tuple[dict, float]:
    """The three `pre`-geometry versions of one original photo and its visible background share.

    `cutout` here is the rebuilt `pre` image, to compare with the saved one.
    """
    small = limit_side(full, cfg.max_side)
    kept = _cut_with(full, small, alpha, cfg, lambda img, mask, fill: img.convert("RGB"))
    mask = _cut_with(full, small, alpha, replace(cfg, clahe_clip=0.0),
                     lambda img, mask, fill: Image.fromarray(np.ascontiguousarray(mask)))
    cutout = composite(kept, np.asarray(mask), cfg.fill)
    boxed = letterbox(kept, cfg.size, cfg.fill)
    gone = widened(place_mask(mask, kept.width, kept.height, cfg.size), dilate)
    return ({"cutout": as_saved(letterbox(cutout, cfg.size, cfg.fill)),
             "crop_background": as_saved(boxed),
             "crop_leaf_greyed": as_saved(greyed(boxed, gone, cfg.fill))},
            visible_share(gone, kept.width, kept.height, cfg.size))


class ConditionDataset(Dataset):
    """All conditions of one test image as uint8, at the size the models see."""

    def __init__(self, frame: pd.DataFrame, cfg: PreprocessConfig, size: int = IMG_SIZE):
        self.rows = frame.to_dict("records")
        self.cfg, self.size = cfg, size

    def __len__(self) -> int:
        return len(self.rows)

    def images(self, i: int) -> tuple[dict, list[float], bool]:
        """`condition -> 512 image`, the visible shares of `REMOVAL`, and whether the rebuilt
        cut-out differs from the saved one."""
        row, fill = self.rows[i], self.cfg.fill
        with Image.open(row["cutout_path"]) as a, Image.open(row["raw_path"]) as b:
            cutout, photo = a.convert("RGB"), b.convert("RGB")
        with Image.open(row["src_path"]) as im:
            full = ImageOps.exif_transpose(im).convert("RGB")
        with Image.open(row["mask"]) as m:
            alpha = np.array(m)
            leaf, box = regions(m, row, photo.width)
        crops, crop_visible = crop_versions(full, alpha, self.cfg)
        differs = not np.array_equal(np.asarray(crops["cutout"]), np.asarray(cutout))
        out = {**crops, "cutout": cutout, "original": photo,
               **removed_variants(photo, leaf, box, fill)}
        shares = [visible_share(widened(w), row["width"], row["height"], photo.width)
                  for w in (leaf, leaf | box)]
        return out, [crop_visible, *shares], differs

    def __getitem__(self, i: int):
        images, shares, differs = self.images(i)
        small = [np.asarray(letterbox(images[c], self.size, self.cfg.fill)) for c in CONDITIONS]
        return (torch.from_numpy(np.stack(small)).permute(0, 3, 1, 2), torch.tensor(shares),
                differs)


def load_images(dataset: ConditionDataset, workers: int) -> tuple[torch.Tensor, np.ndarray, int]:
    """(images [N, conditions, 3, H, W], visible shares [N, 3], rebuilt cut-outs that differ)."""
    size = dataset.size
    images = torch.empty((len(dataset), len(CONDITIONS), 3, size, size), dtype=torch.uint8)
    shares = np.empty((len(dataset), len(REMOVAL)))
    differs, at = 0, 0
    for batch, seen, wrong in DataLoader(dataset, batch_size=16, num_workers=workers):
        images[at:at + len(batch)] = batch
        shares[at:at + len(batch)] = seen.numpy()
        differs += int(wrong.sum())
        at += len(batch)
        if at % 480 == 0:
            print(f"  {at}/{len(dataset)} images built", flush=True)
    return images, shares, differs


@torch.no_grad()
def predict(model: torch.nn.Module, images: torch.Tensor, mean, std, device: torch.device,
            batch: int = 64) -> np.ndarray:
    """Predicted class per image of an (N, 3, H, W) uint8 tensor."""
    mean_t = torch.tensor(mean, device=device).view(1, 3, 1, 1)
    std_t = torch.tensor(std, device=device).view(1, 3, 1, 1)
    model = model.to(device).eval()
    out = []
    for chunk in images.split(batch):
        x = (chunk.to(device).float() / 255.0 - mean_t) / std_t
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            logits = model(x)["logits"]
        out.append(logits.argmax(1).cpu().numpy())
    return np.concatenate(out)


def scores(y: np.ndarray, pred: np.ndarray, sources: np.ndarray, num_classes: int) -> dict:
    """Accuracy, mean recall and macro-F1 over all classes, and accuracy per source dataset."""
    labels = range(num_classes)
    return {"accuracy": float(accuracy_score(y, pred)),
            "balanced_accuracy": float(recall_score(y, pred, labels=labels, average="macro",
                                                    zero_division=0)),
            "macro_f1": float(f1_score(y, pred, labels=labels, average="macro",
                                       zero_division=0)),
            "per_source_accuracy": {str(s): float((pred[sources == s] == y[sources == s]).mean())
                                    for s in np.unique(sources)}}


def reference_scores(train: pd.DataFrame, test: pd.DataFrame, names: list[str]) -> dict:
    """What is reached without looking at the image.

    Guessing uniformly among all classes, or among the species its source dataset has in train
    (expected values), and always naming the most frequent train class, overall or per source.
    """
    index = {n: i for i, n in enumerate(names)}
    y = test["species"].map(index).to_numpy()
    sources = test["source"].to_numpy()

    def top(frame: pd.DataFrame) -> int:
        counts = frame["species"].value_counts()
        return index[sorted(counts[counts == counts.max()].index)[0]]

    by_source = {s: top(g) for s, g in train.groupby("source")}
    in_source = {s: set(g["species"]) for s, g in train.groupby("source")}
    hit = np.array([(sp in in_source[s]) / len(in_source[s])
                    for sp, s in zip(test["species"], sources, strict=True)])
    return {
        "chance, all species": {
            "accuracy": 1 / len(names), "balanced_accuracy": 1 / len(names), "macro_f1": None,
            "per_source_accuracy": {str(s): 1 / len(names) for s in np.unique(sources)}},
        "chance within source": {
            "accuracy": float(hit.mean()), "balanced_accuracy": None, "macro_f1": None,
            "per_source_accuracy": {str(s): float(hit[sources == s].mean())
                                    for s in np.unique(sources)}},
        "majority class": scores(y, np.full(len(y), top(train)), sources, len(names)),
        "majority class per source": scores(
            y, test["source"].map(by_source).to_numpy(), sources, len(names))}


# ---- run --------------------------------------------------------------------------------

def test_frame(index: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(test images with `cutout_path`, `raw_path` and mask data; train originals)."""
    pre = get_splits(Config(variant="pre"))
    raw = get_splits(Config(variant="raw"))["test"][["src_path", "path"]]
    frame = pre["test"].rename(columns={"path": "cutout_path"})
    frame = frame.merge(raw.rename(columns={"path": "raw_path"}), on="src_path",
                        validate="one_to_one")
    frame = frame.merge(index, on="src_path", how="left", validate="one_to_one")
    if frame["mask"].isna().any():
        raise ValueError("test images without a mask: run the `masks` step again")
    return frame, pre["train"]


def sample_sheet(dataset: ConditionDataset, frame: pd.DataFrame, path: Path, seed: int = 42,
                 side: int = 224) -> None:
    """Every condition for two random test images of each source, to check them by eye."""
    picked = frame.groupby("source").sample(2, random_state=seed).index
    sheet = Image.new("RGB", (side * len(CONDITIONS), side * len(picked)), "white")
    for y, i in enumerate(picked):
        images = dataset.images(int(i))[0]
        for x, c in enumerate(CONDITIONS):
            sheet.paste(images[c].resize((side, side)), (x * side, y * side))
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)


def evaluate(a: argparse.Namespace) -> None:
    """Score every finished model on every condition and write `results.json`."""
    cfg = PreprocessConfig.from_yaml(a.config)
    index = pd.read_csv(a.mask_dir / "mask_index.csv")
    check = verify_masks(index, pd.read_csv(a.manifest))
    if any(v for k, v in check.items() if k.endswith("_differs")):
        raise SystemExit(f"the masks differ from the preprocessing manifest: {check}")
    frame, train = test_frame(index)
    if check["images"] != len(frame):
        raise SystemExit("the mask index does not cover exactly the test images")
    kept = frame[frame["status"] == "ok"].reset_index(drop=True)
    print(f"{len(kept)} test images ({len(frame) - len(kept)} without a usable mask left out)")

    dataset = ConditionDataset(kept, cfg)
    sample_sheet(dataset, kept, a.sheet)
    images, shares, rebuilt_differs = load_images(dataset, a.workers)
    check["rebuilt_cutout_differs"] = rebuilt_differs
    if rebuilt_differs:
        raise SystemExit(f"{rebuilt_differs} pre images cannot be rebuilt from the masks")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    runs = load_runs(a.runs)
    wanted = {(r["model"], r["variant"], r["seed"]) for r in runs}
    if len(wanted) != len(runs) or (len(runs) != 16 and not a.allow_partial):
        raise ValueError(f"expected 9 proposed and 7 baseline runs, found {len(runs)} "
                         "(--allow-partial for a draft)")

    names, out_runs, saved, y = None, [], {}, None
    sources = kept["source"].to_numpy()
    for r in runs:
        run = r["dir"]
        meta = json.loads((run / "config.json").read_text(encoding="utf-8"))
        ckpt = torch.load(run / "best.pt", map_location="cpu", weights_only=False)
        if names is None:
            names = list(ckpt["class_names"])
            y = kept["species"].map({n: i for i, n in enumerate(names)}).to_numpy()
        if list(ckpt["class_names"]) != names or meta["img_size"] != IMG_SIZE:
            raise ValueError(f"{run}: class order or input size differs from the other runs")
        model = from_run(run)
        model.load_state_dict(ckpt["state_dict"])
        preds = {c: predict(model, images[:, i], ckpt["mean"], ckpt["std"], device)
                 for i, c in enumerate(CONDITIONS)}
        normal = "original" if r["variant"] == "raw" else "cutout"
        with np.load(run / "test_predictions.npz") as z:
            stored = dict(zip(z["path"].tolist(), z["pred"].tolist(), strict=True))
        path_col = "raw_path" if normal == "original" else "cutout_path"
        differs = int((preds[normal] != kept[path_col].map(stored).to_numpy()).sum())
        if differs > a.max_differs:
            raise ValueError(f"{run}: {differs} predictions on its normal test images differ "
                             "from the stored ones")
        conditions = {c: scores(y, preds[c], sources, len(names)) for c in CONDITIONS}
        for i, c in enumerate(REMOVAL):
            seen = shares[:, i] >= VISIBLE_MIN
            conditions[c]["visible"] = {
                "n": int(seen.sum()),
                **scores(y[seen], preds[c][seen], sources[seen], len(names))}
        out_runs.append({
            "run": run.as_posix(), "model": r["model"], "variant": r["variant"],
            "seed": r["seed"], "checkpoint_sha256": file_sha256(run / "best.pt"),
            "normal_condition": normal, "differs_from_stored": differs,
            "conditions": conditions})
        saved.update({f"{run.name}/{c}": p for c, p in preds.items()})
        print(f"{run.name:28s} " + "  ".join(
            f"{c} {conditions[c]['accuracy']:.4f}" for c in CONDITIONS), flush=True)
        del model

    results = {
        "meta": {"added_after_test_results": True, "split_sha256": file_sha256(Config().split),
                 "images": len(kept), "left_out_no_mask": len(frame) - len(kept),
                 "conditions": list(CONDITIONS), "fill": list(cfg.fill),
                 "dilate_px_at_512": DILATE_PX, "visible_min": VISIBLE_MIN,
                 "preprocess_cfg_sha": cfg.sha256(), "mask_check": check,
                 "visible_background": {
                     c: {"median": float(np.median(shares[:, i])),
                         "images_at_least_min": int((shares[:, i] >= VISIBLE_MIN).sum())}
                     for i, c in enumerate(REMOVAL)},
                 "written": time.strftime("%Y-%m-%d %H:%M:%S")},
        "reference": reference_scores(train, kept, names),
        "runs": out_runs}
    a.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out / "predictions.npz", path=kept["src_path"].to_numpy(str), y=y,
                        visible=shares, **saved)
    (a.out / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"{len(out_runs)} runs -> {a.out / 'results.json'}")


def main(argv: list[str] | None = None) -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("step", choices=("masks", "run"))
    ap.add_argument("--config", default="ml/configs/preprocess.yaml")
    ap.add_argument("--manifest", default="data/processed/preprocessed_manifest.csv")
    ap.add_argument("--mask-dir", type=Path, default=MASK_DIR)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--runs", type=Path, nargs="+",
                    default=[Path("runs/final"), Path("runs/baselines")])
    ap.add_argument("--out", type=Path, default=Path("runs/shortcut"))
    ap.add_argument("--sheet", type=Path,
                    default=Path("reports/figures/phase3/shortcut_conditions.png"))
    ap.add_argument("--max-differs", type=int, default=2,
                    help="allowed differences to stored predictions (GPU float noise)")
    ap.add_argument("--allow-partial", action="store_true", help="draft with missing runs")
    a = ap.parse_args(argv)

    if a.step == "run":
        evaluate(a)
        return
    cfg = PreprocessConfig.from_yaml(a.config)
    test = get_splits(Config(variant="pre"))["test"]
    index = make_masks(test, cfg, a.mask_dir, a.workers)
    index.to_csv(a.mask_dir / "mask_index.csv", index=False)
    check = verify_masks(index, pd.read_csv(a.manifest))
    print(check)
    if any(v for k, v in check.items() if k.endswith("_differs")):
        raise SystemExit("the regenerated masks differ from the preprocessing manifest")


if __name__ == "__main__":
    main()

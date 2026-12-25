"""Does the app's path reproduce the evaluated predictions?

Every raw photo of the run's test split goes through the serving preprocessing and the served
checkpoint; the result is compared with the run's `test_predictions.npz`, and the pixels with the
saved `pre` image the evaluation read. Nothing is chosen from the result.

    python -m ml.tools.serve_check --workers 4
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from ayurleaf.inference import PlantIdentifier
from backend.app.plant.preprocessing import Preprocessor
from backend.app.settings import load_settings

#: largest difference of a probability that still counts as the same (GPU mixed precision)
PROB_TOLERANCE = 1e-3
_WORKER: dict = {}


def _init_worker(config: str, meta: str) -> None:
    _WORKER["pre"] = Preprocessor(Path(config), Path(meta))


def _work(job: tuple[str, str]) -> tuple[np.ndarray, int]:
    """The serving image of one raw photo, and its largest pixel difference from the saved one."""
    raw, saved = job
    with Image.open(raw) as im:
        im.load()
        out, _ = _WORKER["pre"](im)
    with Image.open(saved) as im:
        stored = np.asarray(ImageOps.exif_transpose(im).convert("RGB"), dtype=np.int16)
    mine = np.asarray(out, dtype=np.uint8)
    return mine, int(np.abs(mine.astype(np.int16) - stored).max())


def compare(probs: np.ndarray, saved: np.ndarray, threshold: float,
            pixel_diff: np.ndarray) -> dict:
    """The summary written to `results.json`."""
    diff = np.abs(probs - saved).max(axis=1)
    same_pred = probs.argmax(1) == saved.argmax(1)
    same_known = (probs.max(1) >= threshold) == (saved.max(1) >= threshold)
    return {"n": int(len(probs)), "same_top1": int(same_pred.sum()),
            "same_known_decision": int(same_known.sum()),
            "max_abs_prob_diff": float(diff.max()), "mean_abs_prob_diff": float(diff.mean()),
            "images_over_tolerance": int((diff > PROB_TOLERANCE).sum()),
            "tolerance": PROB_TOLERANCE,
            "images_with_identical_pixels": int((pixel_diff == 0).sum()),
            "max_pixel_diff": int(pixel_diff.max())}


def main(argv: list[str] | None = None) -> None:
    """Run the check and write `runs/serve_check/results.json`."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, help="first N test images only (a trial run)")
    ap.add_argument("--out", type=Path, default=Path("runs/serve_check"))
    a = ap.parse_args(argv)
    settings = load_settings()
    run = settings.checkpoint_dir
    split = pd.read_csv(run / "split_test.csv")
    predictions = np.load(run / "test_predictions.npz")
    row = {p: i for i, p in enumerate(predictions["path"].tolist())}
    if a.limit:
        split = split.head(a.limit)
    identifier = PlantIdentifier(run / "best.pt", settings.device, run / settings.openset_file)
    probs, pixel_diff, start = [], [], time.time()
    init = (str(settings.preprocess_config), str(settings.preprocess_meta))
    jobs = list(zip(split["src_path"], split["path"], strict=True))
    with ProcessPoolExecutor(a.workers, initializer=_init_worker, initargs=init) as pool:
        for n, (image, diff) in enumerate(pool.map(_work, jobs, chunksize=4), 1):
            probs.append(identifier.scores(Image.fromarray(image))[0])
            pixel_diff.append(diff)
            if n % 200 == 0:
                print(f"{n}/{len(jobs)} ({time.time() - start:.0f} s)", flush=True)
    saved = predictions["probs"][[row[p] for p in split["path"]]]
    meta = json.loads(settings.preprocess_meta.read_text(encoding="utf-8"))
    results = {**compare(np.stack(probs), saved, identifier.threshold, np.array(pixel_diff)),
               "partial": bool(a.limit), "model": identifier.info,
               "preprocess_run_key": meta["run_key"], "libraries": meta["libraries"],
               "device": identifier.device.type, "seconds": round(time.time() - start, 1)}
    a.out.mkdir(parents=True, exist_ok=True)
    name = "results.json" if not a.limit else "trial.json"
    (a.out / name).write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()

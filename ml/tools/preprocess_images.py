"""Preprocess every image of the fixed split: the `raw512` and `pre` variants (Phase 3.3).

Every row of `split.csv` is processed with one config, including the unknown class and the
`dropped_leak` images. `raw512` = EXIF orientation + letterbox; `pre` = the full pipeline of
`ayurleaf.preprocess.preprocess_image`. Outputs mirror the folders under `data/raw/`.

The run can be stopped and restarted. Each output folder has one progress log and one state file
holding the run key (config, variant, the two source files, library versions, mask weights). If
the key differs from the stored one, the log is dropped and every image is made again, so one
folder never mixes two pipelines. Files are written under a temporary name first, the old
manifest is removed when a run starts, and the new one is written only when every image
succeeded. Nothing is read from the review tools' mask cache.

    python -m ml.tools.preprocess_images --variant raw512 --workers 4
    python -m ml.tools.preprocess_images --variant pre --workers 4
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

import ayurleaf.preprocess as pp
from ayurleaf.preprocess import (
    MaskFn,
    PreprocessConfig,
    preprocess_image,
    raw_image,
    rembg_mask_fn,
)

VARIANTS = {"raw512": ("raw512", "raw512_manifest.csv"),
            "pre": ("preprocessed", "preprocessed_manifest.csv")}
"""variant -> (folder under the output root, manifest file name)."""

RAW_ROOT = "data/raw"
JPEG_QUALITY = 95
LIBRARIES = ("rembg", "onnxruntime", "pillow", "scikit-image", "scipy", "numpy")


def output_paths(sources: list[str], folder: str) -> dict[str, str]:
    """`src_path -> output path` (POSIX, under `folder`), mirroring the folders under data/raw.

    Two sources that differ only in their extension keep it in the name, so nothing is
    overwritten.
    """
    rel = {s: Path(s).relative_to(RAW_ROOT) for s in sources}
    plain = {s: (Path(folder) / r.with_suffix(".jpg")).as_posix() for s, r in rel.items()}
    counts = pd.Series([p.lower() for p in plain.values()]).value_counts()
    out = {}
    for s, p in plain.items():
        if counts[p.lower()] > 1:
            r = rel[s]
            p = (Path(folder) / r.with_name(f"{r.stem}_{r.suffix[1:]}.jpg")).as_posix()
        out[s] = p
    if len({p.lower() for p in out.values()}) != len(out):
        raise ValueError("two source images map to one output file")
    return out


def review_flags(info: dict, u2net_coverage: float) -> str:
    """Images worth a look by hand (not a failure rule), `;`-separated."""
    flags = []
    if u2net_coverage < 0.01:
        flags.append("u2net_empty")
    if info.get("added_green_share", 0.0) > 0.30:
        flags.append("colour_added_over_30")
    if info.get("border_share", 0.0) > 0.50:
        flags.append("border_over_50")
    if info.get("n_components", 0) > 20:
        flags.append("many_components")
    return ";".join(flags)


def _file_sha256(file: Path) -> str:
    h = hashlib.sha256()
    with file.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def weights_sha256(model: str) -> str:
    """Hash of the weights file rembg will load, or `unknown` if it is not downloaded yet."""
    from rembg.sessions import sessions

    found = sessions[model].resolve_existing(f"{model}.onnx")
    return _file_sha256(Path(found)) if found else "unknown"


def library_versions() -> dict[str, str]:
    """Installed versions of the libraries that decide the output pixels."""
    versions = {}
    for name in LIBRARIES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = "not installed"
    return versions


def run_key(cfg: PreprocessConfig, variant: str) -> tuple[str, dict]:
    """Short hash of everything that decides the pixels of an output folder, and its parts."""
    parts = {"variant": variant, "config": asdict(cfg),
             "preprocess_py_sha256": _file_sha256(Path(pp.__file__)),
             "preprocess_images_py_sha256": _file_sha256(Path(__file__)),
             "libraries": library_versions(),
             "mask_weights_sha256": weights_sha256(cfg.mask_model) if variant == "pre" else None}
    text = json.dumps(parts, sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()[:16], parts


def process_one(src: str, dest: str, variant: str, cfg: PreprocessConfig, root: Path,
                mask_fn: MaskFn | None) -> dict:
    """Write one output image and return its record."""
    with Image.open(root / src) as im:
        im.load()
        img = ImageOps.exif_transpose(im).convert("RGB")
    if variant == "raw512":
        out, record = raw_image(img, cfg), {"status": "raw"}
    else:
        seen: dict[str, float] = {}

        def recorded(small: Image.Image) -> np.ndarray:
            alpha = mask_fn(small)
            seen["u2net_coverage"] = float((alpha > cfg.alpha_threshold).mean())
            return alpha

        out, info = preprocess_image(img, recorded, cfg)
        record = {**info, **seen, "flags": review_flags(info, seen["u2net_coverage"])}
    target = root / dest
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp")
    out.save(tmp, format="JPEG", quality=JPEG_QUALITY)
    os.replace(tmp, target)
    return {"src_path": src, "path": dest, **record}


_WORKER: dict = {}


def _init_worker(model: str, threads: int, variant: str) -> None:
    os.environ["OMP_NUM_THREADS"] = str(threads)     # read by rembg for its onnxruntime session
    _WORKER["mask_fn"] = rembg_mask_fn(model) if variant == "pre" else None


def _work(job: tuple) -> dict:
    src, dest, variant, cfg, root = job
    try:
        return process_one(src, dest, variant, cfg, root, _WORKER["mask_fn"])
    except Exception as err:                          # reported at the end, never skipped silently
        return {"src_path": src, "path": dest, "error": f"{type(err).__name__}: {err}"}


def _read_progress(file: Path, root: Path, dests: dict[str, str]) -> dict[str, dict]:
    done = {}
    if file.exists():
        for line in file.read_text(encoding="utf-8").splitlines():
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:              # a line cut off by a stopped run
                continue
            if ("error" not in rec and rec["path"] == dests.get(rec["src_path"])
                    and (root / rec["path"]).exists()):
                done[rec["src_path"]] = rec
    return done


def _start_folder(out: Path, folder: str, manifest_name: str, key: str, parts: dict) -> Path:
    """Remove this folder's old results, drop a log from another run key, return the log path."""
    report = out / "report"
    stale = [out / manifest_name, out / f"{folder}_meta.json", report / f"{folder}_errors.csv"]
    if folder == VARIANTS["pre"][0]:
        stale += [report / "rembg_failures.csv", report / "preprocess_by_group.csv"]
    for file in stale:
        file.unlink(missing_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    state, progress = out / f"{folder}_state.json", out / f"{folder}_progress.jsonl"
    old = json.loads(state.read_text(encoding="utf-8"))["run_key"] if state.exists() else None
    if old != key:
        progress.unlink(missing_ok=True)      # before the new state is written, never after
        state.write_text(json.dumps({"run_key": key, **parts}, indent=2), encoding="utf-8")
    return progress


def run(split: pd.DataFrame, variant: str, cfg: PreprocessConfig, root: Path, out_root: str,
        workers: int = 1, mask_fn: MaskFn | None = None, log_every: int = 200) -> pd.DataFrame:
    """Process all images of `split` for one variant and return the manifest frame.

    With `workers` 1 the work runs in this process (`mask_fn` may be passed in); otherwise each
    worker builds its own rembg session. Raises after the run if any image failed.
    """
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {sorted(VARIANTS)}")
    if split["path"].duplicated().any():
        raise ValueError("the split file lists an image twice")
    if (root / out_root).resolve().is_relative_to((root / RAW_ROOT).resolve()):
        raise ValueError(f"the output root must not be inside {RAW_ROOT}")
    folder, manifest_name = VARIANTS[variant]
    dests = output_paths(split["path"].tolist(), f"{out_root}/{folder}")
    if variant == "pre" and mask_fn is None and weights_sha256(cfg.mask_model) == "unknown":
        rembg_mask_fn(cfg.mask_model)        # download once, before the key and the workers
    key, parts = run_key(cfg, variant)
    progress = _start_folder(root / out_root, folder, manifest_name, key, parts)
    done = _read_progress(progress, root, dests)
    todo = [(s, dests[s], variant, cfg, root) for s in split["path"] if s not in done]
    print(f"{variant}: {len(split)} images, {len(done)} already done, {len(todo)} to do")

    errors, start = [], time.time()
    with progress.open("a", encoding="utf-8") as log:
        def keep(i: int, rec: dict) -> None:
            if "error" in rec:
                errors.append(rec)
            else:
                done[rec["src_path"]] = rec
                log.write(json.dumps(rec) + "\n")
                log.flush()
            if i % log_every == 0:
                per = (time.time() - start) / i
                print(f"  {i}/{len(todo)}  {per:.2f} s/image, about "
                      f"{per * (len(todo) - i) / 3600:.1f} h left", flush=True)

        if workers <= 1:
            _WORKER["mask_fn"] = mask_fn or (
                rembg_mask_fn(cfg.mask_model) if variant == "pre" and todo else None)
            for i, job in enumerate(todo, 1):
                keep(i, _work(job))
        elif todo:
            threads = max(1, (os.cpu_count() or 4) // workers)
            with ProcessPoolExecutor(workers, initializer=_init_worker,
                                     initargs=(cfg.mask_model, threads, variant)) as pool:
                futures = [pool.submit(_work, job) for job in todo]
                for i, fut in enumerate(as_completed(futures), 1):
                    keep(i, fut.result())
    if errors:
        report = root / out_root / "report" / f"{folder}_errors.csv"
        report.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(errors).to_csv(report, index=False)
        raise RuntimeError(f"{len(errors)} images failed (see {report}); no manifest written")

    cols = split[["path", "split", "species", "source", "group"]].rename(
        columns={"path": "src_path"})
    records = pd.DataFrame([done[s] for s in split["path"]])
    manifest = records.merge(cols, on="src_path", how="left", validate="one_to_one")
    manifest["cfg_sha"] = cfg.sha256()
    manifest["run_key"] = key
    manifest.attrs["run"] = {"run_key": key, **parts}
    return manifest


def run_metadata(cfg: PreprocessConfig, split_file: Path, manifest: pd.DataFrame) -> dict:
    """What is needed to say which pipeline produced a manifest returned by `run`."""
    return {"cfg_sha": cfg.sha256(), **manifest.attrs["run"], "images": len(manifest),
            "split_sha256": _file_sha256(split_file),
            "status_by_source": manifest.groupby(["source", "status"]).size().unstack(
                fill_value=0).to_dict(orient="index"),
            "written": time.strftime("%Y-%m-%d %H:%M:%S")}


def group_table(manifest: pd.DataFrame) -> pd.DataFrame:
    """Mask behaviour per source and species (to look for shortcuts before training)."""
    cols = [c for c in ("coverage", "added_green_share", "removed_share", "border_share",
                        "crop_share", "out_scale")
            if c in manifest.columns]
    frame = manifest.assign(fallback=(manifest["status"] == "fallback").astype(float))
    g = frame.groupby(["source", "species"])
    return g[["fallback", *cols]].mean().assign(images=g.size()).reset_index()


def species_grids(manifest: pd.DataFrame, root: Path, out_dir: Path, per_class: int = 8,
                  seed: int = 0, side: int = 256) -> int:
    """One JPEG per species: `per_class` train images, original above preprocessed."""
    out_dir.mkdir(parents=True, exist_ok=True)
    train = manifest[manifest["split"] == "train"]
    for species, g in train.groupby("species"):
        rows = g.sample(min(per_class, len(g)), random_state=seed)
        sheet = Image.new("RGB", (side * len(rows), side * 2), "white")
        for x, r in enumerate(rows.itertuples()):
            for y, p in enumerate((r.src_path, r.path)):
                with Image.open(root / p) as im:
                    im.draft("RGB", (side * 2, side * 2))
                    thumb = ImageOps.exif_transpose(im).convert("RGB")
                thumb.thumbnail((side, side))
                sheet.paste(thumb, (x * side, y * side))
        sheet.save(out_dir / f"{species.replace(' ', '_')}.jpg", quality=85)
    return int(train["species"].nunique())


def main(argv: list[str] | None = None) -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--variant", choices=sorted(VARIANTS), required=True)
    ap.add_argument("--split", default="data/processed/split.csv")
    ap.add_argument("--config", default="ml/configs/preprocess.yaml")
    ap.add_argument("--root", default=".")
    ap.add_argument("--out-root", default="data/processed")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(argv)

    cfg = PreprocessConfig.from_yaml(a.config)
    root, split_file = Path(a.root), Path(a.split)
    manifest = run(pd.read_csv(split_file), a.variant, cfg, root, a.out_root, a.workers)
    out = root / a.out_root
    folder, name = VARIANTS[a.variant]
    manifest.to_csv(out / f"{name}.tmp", index=False)
    os.replace(out / f"{name}.tmp", out / name)
    (out / f"{folder}_meta.json").write_text(
        json.dumps(run_metadata(cfg, split_file, manifest), indent=2), encoding="utf-8")
    if a.variant == "pre":
        report = out / "report"
        report.mkdir(parents=True, exist_ok=True)
        failed = manifest[manifest["status"] == "fallback"]
        failed.to_csv(report / "rembg_failures.csv", index=False)
        group_table(manifest).to_csv(report / "preprocess_by_group.csv", index=False)
        n = species_grids(manifest, root, report / "preprocess_grids")
        print(f"{len(failed)} fallbacks -> {report / 'rembg_failures.csv'}; {n} species grids")
    print(f"{len(manifest)} images -> {out / name}")


if __name__ == "__main__":
    main()

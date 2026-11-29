"""Scan the plant image datasets and write a leakage-safe manifest.

Steps:
1. Read ``datasets.yaml`` and ``label_map.csv``; refuse to run if any label-map row is
   incomplete (blank ``scientific_name``, "to verify" in ``notes``, bad ``role``).
2. Scan every dataset (label = parent folder), refuse if a folder has no label-map row.
3. Check every image (PIL ``verify`` + full decode); broken files go to ``skipped.csv``.
4. Perceptual hash (``imagehash.phash``) per image; pairs with Hamming distance
   <= ``max_distance`` are merged into one group with union-find, within and across datasets.
   With ``merge_across_species: false`` only same-species pairs are merged; cross-species
   pairs are still written to ``duplicates.csv`` (``merged`` = False) for label review.
   The group id is the smallest path in the component, so the result is deterministic.
5. Write ``manifest.csv`` (path, species, source, group, role, raw_label), ``duplicates.csv``
   and ``skipped.csv``. ``data/raw`` is only read.

Usage:
    python -m ml.tools.build_manifest --config ml/configs/datasets.yaml [--workers 4]
"""
from __future__ import annotations

import argparse
import logging
import os
import re
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import imagehash
import numpy as np
import pandas as pd
import yaml
from PIL import Image, ImageOps

log = logging.getLogger("build_manifest")

LABEL_MAP_COLUMNS = ["source", "raw_label", "scientific_name", "role", "notes"]
ROLES = {"class", "unknown_test"}
MANIFEST_COLUMNS = ["path", "species", "source", "group", "role", "raw_label"]
DUPLICATE_COLUMNS = [
    "path_a", "path_b", "distance", "source_a", "source_b",
    "species_a", "species_b", "cross_source", "cross_species", "merged",
]
# Filename stems that suggest an augmented copy (checked on the lower-cased stem).
AUG_PATTERN = re.compile(
    r"(?:^|[^a-z])(aug\w*|flip\w*|rot(?:at\w*)?|mirror\w*|bright\w*|zoom\w*|noise|blur\w*|crop\w*)"
    r"(?:[^a-z]|$)"
)
DRAFT_SIZE = (512, 512)  # JPEG draft decode target; the whole stream is still decoded.


class LabelMapError(ValueError):
    """The label map is incomplete or does not cover every dataset folder."""


@dataclass(frozen=True)
class ImageCheck:
    """Result of opening and hashing one image."""

    path: str
    ok: bool
    phash: str  # hex string, "" if not ok
    reason: str  # "" if ok


# --------------------------------------------------------------------------- config / labels


def load_config(path: str | Path) -> dict:
    """Load ``datasets.yaml``."""
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if cfg.get("phash", {}).get("hash_size", 8) != 8:
        raise ValueError("Only phash hash_size 8 (64-bit hashes) is supported.")
    return cfg


def load_label_map(path: str | Path) -> pd.DataFrame:
    """Load and validate ``label_map.csv``; raise ``LabelMapError`` listing every problem."""
    lm = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")
    missing = [c for c in LABEL_MAP_COLUMNS if c not in lm.columns]
    if missing:
        raise LabelMapError(f"label map is missing columns: {missing}")
    lm = lm.apply(lambda s: s.str.strip())

    problems: list[str] = []
    for _, r in lm.iterrows():
        key = f"{r.source}/{r.raw_label}"
        if not r.scientific_name:
            problems.append(f"{key}: blank scientific_name")
        if "to verify" in r.notes.lower():
            problems.append(f"{key}: notes say 'to verify'")
        if r.role not in ROLES:
            problems.append(f"{key}: role '{r.role}' not in {sorted(ROLES)}")
    dup = lm[lm.duplicated(["source", "raw_label"], keep=False)]
    for key in sorted(set(dup.source + "/" + dup.raw_label)):
        problems.append(f"{key}: listed more than once")
    if problems:
        raise LabelMapError("label map is not ready:\n  " + "\n  ".join(problems))
    return lm


# --------------------------------------------------------------------------- scanning


def scan_datasets(cfg: dict, base_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """List image files per dataset.

    Returns (files, ignored): ``files`` has path (POSIX, relative to ``base_dir``), source and
    raw_label (parent folder name); ``ignored`` lists files with other extensions.
    """
    exts = {e.lower() for e in cfg["extensions"]}
    rows, ignored = [], []
    for ds in cfg["datasets"]:
        if ds.get("label_rule", "parent_dir") != "parent_dir":
            raise ValueError(f"{ds['name']}: unsupported label_rule {ds['label_rule']!r}")
        root = base_dir / ds["root"]
        if not root.is_dir():
            raise FileNotFoundError(f"{ds['name']}: root {root} does not exist")
        n = 0
        for p in sorted(root.rglob("*")):
            if not p.is_file() or p.name == ".gitkeep":
                continue
            rel = p.relative_to(base_dir).as_posix()
            if p.suffix.lower() not in exts:
                ignored.append({"path": rel, "reason": f"extension {p.suffix!r} not in config"})
                continue
            rows.append({"path": rel, "source": ds["name"], "raw_label": p.parent.name})
            n += 1
        expected = ds.get("expected_count")
        if expected is not None and n != expected:
            log.warning("%s: found %d images, expected %d", ds["name"], n, expected)
    files = pd.DataFrame(rows, columns=["path", "source", "raw_label"])
    files = files.sort_values("path", kind="stable").reset_index(drop=True)
    return files, pd.DataFrame(ignored, columns=["path", "reason"])


def apply_label_map(files: pd.DataFrame, lm: pd.DataFrame) -> pd.DataFrame:
    """Add species and role; raise ``LabelMapError`` if any folder has no label-map row."""
    keyed = lm.set_index(["source", "raw_label"])[["scientific_name", "role"]]
    found = set(zip(files.source, files.raw_label, strict=True))
    unmapped = sorted(found - set(keyed.index))
    if unmapped:
        lines = [f"{s}/{r}" for s, r in unmapped]
        raise LabelMapError("folders with no label-map row:\n  " + "\n  ".join(lines))
    unused = sorted(set(keyed.index) - found)
    for s, r in unused:
        log.warning("label-map row %s/%s matches no folder on disk", s, r)
    out = files.join(keyed, on=["source", "raw_label"])
    return out.rename(columns={"scientific_name": "species"})


def looks_augmented(path: str) -> bool:
    """True if the filename stem matches a typical augmentation suffix."""
    return bool(AUG_PATTERN.search(Path(path).stem.lower()))


# --------------------------------------------------------------------------- image checks


def check_image(path: str, base_dir: str) -> ImageCheck:
    """Verify one image and compute its perceptual hash.

    ``verify()`` checks the file structure; the second open decodes the whole stream (JPEG
    draft mode only lowers the output resolution), so truncated files fail here too.
    """
    full = os.path.join(base_dir, path)
    try:
        with Image.open(full) as im:
            im.verify()
        with Image.open(full) as im:
            im.draft("RGB", DRAFT_SIZE)
            im.load()
            im = ImageOps.exif_transpose(im).convert("RGB")
            h = imagehash.phash(im, hash_size=8)
        return ImageCheck(path, True, str(h), "")
    except Exception as e:  # any decode failure means the file is skipped
        return ImageCheck(path, False, "", f"{type(e).__name__}: {e}")


def _check_star(args: tuple[str, str]) -> ImageCheck:
    return check_image(*args)


def check_images(
    files: pd.DataFrame, base_dir: Path, cache_path: Path | None, workers: int
) -> pd.DataFrame:
    """Check and hash every file, reusing cached results when size and mtime are unchanged."""
    stat = {}
    for p in files.path:
        st = (base_dir / p).stat()
        stat[p] = (st.st_size, st.st_mtime_ns)

    cached: dict[str, ImageCheck] = {}
    if cache_path is not None and cache_path.exists():
        c = pd.read_csv(cache_path, dtype=str, keep_default_na=False)
        for r in c.itertuples(index=False):
            if r.path in stat and stat[r.path] == (int(r.size), int(r.mtime_ns)):
                cached[r.path] = ImageCheck(r.path, r.ok == "True", r.phash, r.reason)

    todo = [p for p in files.path if p not in cached]
    log.info("checking %d images (%d cached), workers=%d", len(todo), len(cached), workers)
    args = [(p, str(base_dir)) for p in todo]
    if workers > 1 and len(todo) > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            fresh = list(ex.map(_check_star, args, chunksize=32))
    else:
        fresh = [check_image(*a) for a in args]
    results = {**cached, **{r.path: r for r in fresh}}

    out = pd.DataFrame(
        [
            {
                "path": p,
                "size": stat[p][0],
                "mtime_ns": stat[p][1],
                "ok": results[p].ok,
                "phash": results[p].phash,
                "reason": results[p].reason,
            }
            for p in files.path
        ]
    )
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(cache_path, index=False, lineterminator="\n")
    return out


# --------------------------------------------------------------------------- grouping


def hex_to_uint64(hashes: list[str]) -> np.ndarray:
    """Convert 16-digit hex phash strings to a uint64 array."""
    return np.array([int(h, 16) for h in hashes], dtype=np.uint64)


def near_duplicate_pairs(
    hashes: np.ndarray, max_distance: int, chunk: int = 256
) -> list[tuple[int, int, int]]:
    """All index pairs (i < j) with Hamming distance <= ``max_distance``, sorted."""
    n = len(hashes)
    pairs: list[tuple[int, int, int]] = []
    for i0 in range(0, n, chunk):
        i1 = min(i0 + chunk, n)
        d = np.bitwise_count(hashes[i0:i1, None] ^ hashes[None, :])
        ii, jj = np.nonzero(d <= max_distance)
        keep = jj > ii + i0
        for i, j in zip(ii[keep], jj[keep], strict=True):
            pairs.append((int(i + i0), int(j), int(d[i, j])))
    pairs.sort()
    return pairs


def assign_groups(paths: list[str], pairs: list[tuple[int, int, int]]) -> list[str]:
    """Union-find over the pairs; each group is named after its smallest path."""
    parent = list(range(len(paths)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, j, _ in pairs:
        ri, rj = find(i), find(j)
        if ri != rj:
            # keep the root whose path sorts first, so the name does not depend on pair order
            if paths[rj] < paths[ri]:
                ri, rj = rj, ri
            parent[rj] = ri
    return [paths[find(i)] for i in range(len(paths))]


# --------------------------------------------------------------------------- main


def build_manifest(
    config_path: str | Path, base_dir: str | Path = ".", workers: int = 4
) -> pd.DataFrame:
    """Run the whole pipeline and write all outputs; returns the manifest."""
    base = Path(base_dir).resolve()
    cfg = load_config(config_path)
    outs = {k: base / v for k, v in cfg["outputs"].items() if k != "report_dir"}
    lm = load_label_map(base / cfg["label_map"])

    files, ignored = scan_datasets(cfg, base)
    files = apply_label_map(files, lm)

    aug = files[files.path.map(looks_augmented)]
    if len(aug):
        log.warning("%d filenames look augmented, e.g. %s", len(aug), aug.path.iloc[0])

    checks = check_images(files, base, outs.get("phash_cache"), workers)
    bad = checks[~checks.ok]
    skipped = pd.concat(
        [ignored, bad[["path", "reason"]]], ignore_index=True
    ).sort_values("path", kind="stable")

    good = files[checks.ok.values].reset_index(drop=True)
    hashes = hex_to_uint64(checks.loc[checks.ok, "phash"].tolist())
    pairs = near_duplicate_pairs(hashes, int(cfg["phash"]["max_distance"]))
    across = bool(cfg["phash"].get("merge_across_species", True))
    species = good.species.tolist()
    merge = [p for p in pairs if across or species[p[0]] == species[p[1]]]
    good["group"] = assign_groups(good.path.tolist(), merge)
    manifest = good[MANIFEST_COLUMNS]

    dups = pd.DataFrame(
        [
            {
                "path_a": good.path[i], "path_b": good.path[j], "distance": d,
                "source_a": good.source[i], "source_b": good.source[j],
                "species_a": species[i], "species_b": species[j],
                "cross_source": good.source[i] != good.source[j],
                "cross_species": species[i] != species[j],
                "merged": across or species[i] == species[j],
            }
            for i, j, d in pairs
        ],
        columns=DUPLICATE_COLUMNS,
    )

    for key, df in [("manifest", manifest), ("duplicates", dups), ("skipped", skipped)]:
        outs[key].parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(outs[key], index=False, lineterminator="\n", encoding="utf-8")

    n_groups = manifest.group.nunique()
    log.info(
        "manifest: %d images, %d species, %d groups; skipped %d; duplicate pairs %d "
        "(%d cross-source, %d cross-species)",
        len(manifest), manifest.species.nunique(), n_groups, len(skipped), len(dups),
        int(dups.cross_source.sum()), int(dups.cross_species.sum()),
    )
    if dups.cross_species.any():
        log.warning(
            "%d near-duplicate pairs have different species labels (%s); see %s",
            int(dups.cross_species.sum()),
            "merged" if across else "not merged, listed for review", outs["duplicates"],
        )
    return manifest


def main(argv: list[str] | None = None) -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", required=True, help="datasets.yaml")
    ap.add_argument("--base-dir", default=".", help="paths in the config are relative to this")
    ap.add_argument("--workers", type=int, default=4, help="processes for image checks (<=4)")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    build_manifest(a.config, a.base_dir, min(a.workers, 4))


if __name__ == "__main__":
    main()

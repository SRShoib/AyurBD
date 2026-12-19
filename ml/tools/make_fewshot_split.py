"""Few-shot splits: k training images per species, everything else as in the fixed split.

Derived from `data/processed/split.csv`; nothing is re-split. Val, test, unknown and dropped rows
are unchanged, so every run is tested on the same images as the main runs. The k images of a
species are chosen once with a fixed seed, spread over near-copy groups and sources
(`augment.select_originals`), and the 5 images are a subset of the 10. The training seeds do not
change them.

No augmentation. With k = 5 a plain epoch has only 4 batches, so `augmented_manifest.csv` lists
the k preprocessed images of each species repeated up to `--per-class` rows: the same pixels,
only a longer epoch. Use it with `--variant aug`; `--variant pre` with `split.csv` alone gives the
plain k images.

    python -m ml.tools.make_fewshot_split
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from ayurleaf.data import check_split, file_sha256
from ml.tools.augment import select_originals

SHOTS = (5, 10)
SEED = 42
PER_CLASS = 100


def fewshot_split(df: pd.DataFrame, k: int, seed: int = SEED) -> pd.DataFrame:
    """`df` with the train rows cut to `k` per species; all other rows are kept as they are."""
    train = df[df["split"] == "train"]
    short = train.groupby("species").size()
    if (short < k).any():
        names = sorted(short[short < k].index)
        raise ValueError(f"species with fewer than {k} train images: {names}")
    picked = pd.concat([select_originals(g, k, seed) for _, g in train.groupby("species")])
    out = pd.concat([df[df["split"] != "train"], picked])
    out = out.sort_values("path").reset_index(drop=True)
    check_split(out[out["split"] != "dropped_leak"])
    return out


def repeated_manifest(split: pd.DataFrame, pre_paths: dict[str, str],
                      per_class: int) -> pd.DataFrame:
    """Train list in the augmented-manifest format: every chosen image repeated, no new pixels."""
    train = split[split["split"] == "train"]
    rows = []
    for species, g in train.groupby("species"):
        if per_class % len(g):
            raise ValueError(f"{per_class} rows do not divide over {len(g)} images of {species}")
        rows.extend([g] * (per_class // len(g)))
    out = pd.concat(rows).sort_values("path").reset_index(drop=True)
    missing = sorted(set(out["path"]) - set(pre_paths))
    if missing:
        raise ValueError(f"{len(missing)} images are missing from the preprocessed manifest")
    return pd.DataFrame({
        "path": out["path"].map(pre_paths), "src_path": out["path"], "species": out["species"],
        "source": out["source"], "group": out["group"], "kind": "original"})


def write(out_dir: Path, frame: pd.DataFrame, manifest: pd.DataFrame, meta: dict,
          pre_manifest: str) -> None:
    """Write the split, the repeated train list and their hashes; never change existing files."""
    split_file = out_dir / "split.csv"
    files = {split_file: frame, out_dir / "augmented_manifest.csv": manifest}
    texts = {f: d.to_csv(index=False, lineterminator="\n").encode() for f, d in files.items()}
    for file, text in texts.items():          # check both before writing either
        if file.exists() and file.read_bytes() != text:
            raise FileExistsError(f"{file} exists with other content; runs may depend on it")
    out_dir.mkdir(parents=True, exist_ok=True)
    for file, text in texts.items():
        file.write_bytes(text)
    hashes = {"split_sha256": file_sha256(split_file),
              "preprocessed_manifest_sha256": file_sha256(pre_manifest)}
    (out_dir / "augmented_meta.json").write_text(json.dumps(hashes, indent=2), encoding="utf-8")
    (out_dir / "split_meta.json").write_text(json.dumps({**meta, **hashes}, indent=2),
                                             encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--split", default="data/processed/split.csv")
    ap.add_argument("--pre-manifest", default="data/processed/preprocessed_manifest.csv")
    ap.add_argument("--out-root", default="data/processed/protocols")
    ap.add_argument("--shots", type=int, nargs="+", default=list(SHOTS))
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--per-class", type=int, default=PER_CLASS)
    a = ap.parse_args(argv)

    df = pd.read_csv(a.split)
    pre = pd.read_csv(a.pre_manifest, usecols=["src_path", "path"])
    pre_paths = dict(zip(pre["src_path"], pre["path"], strict=True))
    for k in a.shots:
        frame = fewshot_split(df, k, a.seed)
        manifest = repeated_manifest(frame, pre_paths, a.per_class)
        counts = frame["split"].value_counts().to_dict()
        meta = {"protocol": "fewshot", "k": k, "choice_seed": a.seed, "per_class_rows": a.per_class,
                "parent_split_sha256": file_sha256(a.split), "counts": counts}
        write(Path(a.out_root) / f"fewshot_k{k}", frame, manifest, meta, a.pre_manifest)
        print(f"fewshot_k{k}: {counts} | {len(manifest)} train rows per epoch")


if __name__ == "__main__":
    main()

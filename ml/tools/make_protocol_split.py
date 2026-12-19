"""Split files for leave-one-dataset-out (LODO) and held-out-species open-set runs (Phase 3.9).

Both are derived from the fixed split file, never re-split, so its groups (near-copy and burst
links) and the exclude list still apply. The fixed split file itself is not changed.

LODO, one per source: test = every image of the held-out source (whatever its split in the fixed
file) whose species has train images elsewhere; train and val = the fixed train and val images of
the other sources, without any group that also occurs in the held-out source. `unknown` holds only
Gustavia images of the held-out source, so that known and unknown test images share a domain.
`leak_sim` is computed again, against the LODO train set, from the cached DINOv2 embeddings.

Open-set rotation, one per held-out species set: train, val and test = the fixed split without
those species; `unknown` = every image of those species. Gustavia is left out (it is scored with
every main run).

    python -m ml.tools.make_protocol_split
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from ayurleaf.data import DROPPED, check_split, file_sha256
from ml.tools.leakage_audit import load_embeddings, nearest_train

BASE = ["path", "species", "source", "group", "role", "split"]
SIMILARITY_CUTS = (0.95, 0.97)


def lodo_split(df: pd.DataFrame, source: str) -> tuple[pd.DataFrame, dict]:
    """The LODO split frame for `source` and the counts of what was left out."""
    known = df[df["split"] != "unknown"]
    held = known[known["source"] == source]
    if held.empty:
        raise ValueError(f"source {source!r} is not in the split file")
    others = known[known["source"] != source]
    pool = others[others["split"].isin(["train", "val"])]
    shared = pool["group"].isin(set(held["group"]))
    pool = pool[~shared]
    seen = set(pool.loc[pool["split"] == "train", "species"])
    test = held[held["species"].isin(seen)].assign(split="test")
    unknown = df[(df["split"] == "unknown") & (df["source"] == source)
                 & ~df["group"].isin(set(pool["group"]))]
    out = pd.concat([pool[pool["species"].isin(seen)], test, unknown])
    out = out[BASE].assign(protocol="lodo").sort_values("path").reset_index(drop=True)
    check_split(out)
    info = {"protocol": "lodo", "held_out_source": source,
            "train_val_dropped_shared_group": int(shared.sum()),
            "held_images_of_species_without_train": int(len(held) - len(test)),
            "test_species": sorted(set(test["species"])),
            "classes": len(seen),
            "classes_without_val": sorted(seen - set(out.loc[out["split"] == "val", "species"]))}
    return out, info


def rotation_species(classes: list[str], n_rotations: int, per_rotation: int,
                     seed: int) -> list[list[str]]:
    """`n_rotations` species sets of `per_rotation` each, drawn without overlap."""
    if n_rotations * per_rotation >= len(classes):
        raise ValueError("the rotations would hold out every class")
    order = np.random.default_rng(seed).permutation(sorted(classes))
    return [sorted(str(s) for s in order[i * per_rotation:(i + 1) * per_rotation])
            for i in range(n_rotations)]


def rotation_split(df: pd.DataFrame, held: list[str]) -> tuple[pd.DataFrame, dict]:
    """The split frame that treats the species in `held` as unknown."""
    known = df[df["split"] != "unknown"]
    missing = set(held) - set(known["species"])
    if missing:
        raise ValueError(f"species not in the split file: {sorted(missing)}")
    unknown = known[known["species"].isin(held)].assign(role="unknown_test", split="unknown")
    rest = known[~known["species"].isin(held) & (known["split"] != DROPPED)]
    shared = rest["group"].isin(set(unknown["group"]))
    rest = rest[~shared]
    keep = BASE + [c for c in ("leak_sim", "group_leak") if c in df.columns]
    out = pd.concat([rest, unknown])[keep].assign(protocol="rotation")
    out = out.sort_values("path").reset_index(drop=True)
    check_split(out, classes=sorted(set(known["species"]) - set(held)))
    info = {"protocol": "rotation", "held_out_species": sorted(held),
            "dropped_shared_group": int(shared.sum()),
            "classes": int(rest["species"].nunique())}
    return out, info


def add_similarity(frame: pd.DataFrame, manifest_paths: list[str],
                   emb: np.ndarray) -> pd.DataFrame:
    """`frame` with `leak_sim` of every val/test image to its nearest train image in `frame`.

    Exhaustive (every train image, 8 flips/rotations, `leakage_audit.nearest_train`); rounded to
    6 decimals so that a rerun writes the same bytes.
    """
    index = {p: i for i, p in enumerate(manifest_paths)}
    train = frame.loc[frame["split"] == "train", "path"].map(index).to_numpy()
    held = frame["split"].isin(["val", "test"])
    best = nearest_train(emb, frame.loc[held, "path"].map(index).to_numpy(), train)[0]
    out = frame.copy()
    out.loc[held, "leak_sim"] = np.round(best.astype(float), 6)
    return out


def similarity_counts(frame: pd.DataFrame) -> dict[str, dict[str, int]]:
    """Val and test images at or above each similarity cut to their nearest train image."""
    return {name: {f"{t:g}": int((frame.loc[frame["split"] == name, "leak_sim"] >= t).sum())
                   for t in SIMILARITY_CUTS} for name in ("val", "test")}


def build_all(df: pd.DataFrame, cfg: dict, classes: list[str]) -> dict[str, tuple]:
    """`name -> (split frame, info)` for every protocol in the config."""
    out = {f"lodo_{s}": lodo_split(df, s) for s in cfg["lodo"]["sources"]}
    rot = cfg["open_set_rotations"]
    sets = rotation_species(classes, rot["n_rotations"], rot["species_per_rotation"], rot["seed"])
    for i, held in enumerate(sets, start=1):
        out[f"rotation_{i}"] = rotation_split(df, held)
    return out


def write(out_dir: Path, frame: pd.DataFrame, meta: dict, overwrite: bool) -> None:
    """Write `split.csv` and `split_meta.json`; refuse to change an existing split file."""
    text = frame.to_csv(index=False, lineterminator="\n")
    split_file = out_dir / "split.csv"
    if split_file.exists() and not overwrite and split_file.read_bytes() != text.encode():
        raise FileExistsError(f"{split_file} exists with other content (runs may depend on it); "
                              "pass --overwrite to replace it")
    out_dir.mkdir(parents=True, exist_ok=True)
    split_file.write_bytes(text.encode())
    meta = {**meta, "split_sha256": file_sha256(split_file)}
    (out_dir / "split_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--split", default="data/processed/split.csv")
    ap.add_argument("--config", default="ml/configs/protocols.yaml")
    ap.add_argument("--classes", default="ml/configs/classes.yaml")
    ap.add_argument("--manifest", default="data/processed/manifest.csv")
    ap.add_argument("--embeddings", default="data/processed/embeddings/dinov2_s14.npz")
    ap.add_argument("--no-similarity", action="store_true",
                    help="LODO files without leak_sim (tests)")
    ap.add_argument("--out-root", default="data/processed/protocols")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args(argv)

    df = pd.read_csv(a.split)
    cfg = yaml.safe_load(Path(a.config).read_text(encoding="utf-8"))
    classes = yaml.safe_load(Path(a.classes).read_text(encoding="utf-8"))["classes"]
    if not a.no_similarity:
        paths = pd.read_csv(a.manifest)["path"].tolist()
        emb = load_embeddings(a.embeddings, paths)
    parent = file_sha256(a.split)
    for name, (frame, info) in build_all(df, cfg, classes).items():
        if info["protocol"] == "lodo" and not a.no_similarity:
            frame = add_similarity(frame, paths, emb)
        counts = frame["split"].value_counts().to_dict()
        meta = {**info, "parent_split_sha256": parent, "counts": counts}
        if "leak_sim" in frame.columns:
            meta["images_near_train"] = similarity_counts(frame)
        write(Path(a.out_root) / name, frame, meta, a.overwrite)
        print(f"{name}: {counts} | {info['classes']} classes"
              + (f" | test near train {meta['images_near_train']['test']}"
                 if "images_near_train" in meta else ""))


if __name__ == "__main__":
    main()

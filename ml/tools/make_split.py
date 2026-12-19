"""Build the one fixed train/val/test split used by every Phase 3 experiment.

Input: the manifest (`path, species, source, group, role`), the approved class list and the
exclude list (images the researcher removed after the cross-species review; `data/raw/` is never
edited). The raw images are split once, before any preprocessing or augmentation:

- `role == unknown_test` images (e.g. Gustavia) go to `unknown` and are never trained on.
- Known images are split with `StratifiedGroupKFold(20 folds)`: stratified by species, and all
  images of a near-duplicate group land in the same fold. Folds 0-13 -> train, 14-16 -> val,
  17-19 -> test, i.e. about 70/15/15 at group level; the real percentages are reported.
- Every class must appear in all three splits, and no group may appear in two splits.
- Cross-split near copies (researcher's rule, 2026-12-06): every val/test image whose most
  similar train image (DINOv2 ViT-S/14, 8 flips/rotations) has cosine similarity >= 0.98 gets
  `split = "dropped_leak"` and is not used for val/test. Train is never changed. The original
  split is kept in `orig_split` and the similarity in `leak_sim`.

    python -m ml.tools.make_split --split-seed 42
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
from pathlib import Path

import pandas as pd
import yaml
from sklearn.model_selection import StratifiedGroupKFold

from ayurleaf.data import DROPPED, _check_dropped, check_split
from ml.tools.leakage_audit import audit, load_embeddings

N_FOLDS = 20
TRAIN_FOLDS = range(0, 14)
VAL_FOLDS = range(14, 17)
TEST_FOLDS = range(17, 20)
SPLITS = ("train", "val", "test", "unknown")
BAND = (10.0, 20.0)
"""Share of a class (percent) that val and test should each hold; classes outside are flagged."""


def sha256_file(path: str | Path) -> str:
    """sha256 of a file's bytes."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


CODE_FILES = ("ml/tools/make_split.py", "ml/tools/leakage_checks.py", "ml/tools/leakage_audit.py",
              "ml/tools/near_copy_audit.py", "ml/ayurleaf/data.py")
"""Source files whose hashes are stored with the split (the tree is usually uncommitted)."""


def dirty_tree() -> bool | None:
    """Whether the git working tree has uncommitted changes (None if git is unavailable)."""
    try:
        out = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True,
                             timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    return bool(out.stdout.strip())


def versions() -> dict:
    """Library versions and git commit, stored with the split (the fold assignment depends on
    the scikit-learn version)."""
    import numpy
    import sklearn
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                                timeout=10).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        commit = None
    return {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
            "pandas": pd.__version__, "numpy": numpy.__version__, "git_commit": commit}


def load_classes(path: str | Path) -> list[str]:
    """Approved class list from `classes.yaml` (refuses an unapproved list)."""
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not data.get("approved"):
        raise ValueError(f"{path} is not approved")
    return list(data["classes"])


def load_excluded(path: str | Path) -> set[str]:
    """Paths listed in the exclude CSV (column `path`). A missing file is an error: the split
    must not be made before the cross-species review has been applied (`--no-exclude` to skip)."""
    if not Path(path).exists():
        raise FileNotFoundError(
            f"{path} not found. Apply the cross-pair decisions first "
            f"(python -m ml.tools.review_cross_pairs --apply ...) or pass --no-exclude.")
    return set(pd.read_csv(path)["path"])


def load_linked_pairs(paths: str | Path | list[str | Path] | None) -> list[tuple[str, str]]:
    """Pairs of images that must share a split, from one or more CSV files (`path_a, path_b`).

    A file with a `decision` column (exported review decisions) contributes only its
    `keep_both` rows: the same photo kept under two labels. A file without one (the near-copy
    audit's same-species links) contributes every row. A listed file that does not exist is an
    error (a silently skipped review file would hide missing decisions).
    """
    if paths is None:
        return []
    files = [paths] if isinstance(paths, (str, Path)) else list(paths)
    out: list[tuple[str, str]] = []
    for f in files:
        if not Path(f).exists():
            raise FileNotFoundError(f"linked-pairs file not found: {f}")
        d = pd.read_csv(f)
        if "decision" in d.columns:
            d = d[d["decision"] == "keep_both"]
        out += list(zip(d["path_a"], d["path_b"], strict=True))
    return out


def _link_groups(df: pd.DataFrame, pairs: list[tuple[str, str]]) -> pd.DataFrame:
    """Merge the `group` of each linked pair (union-find over group names)."""
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    g = dict(zip(df["path"], df["group"], strict=True))
    for a, b in pairs:
        if a in g and b in g:
            ra, rb = find(g[a]), find(g[b])
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb)
    out = df.copy()
    out["group"] = [find(x) for x in out["group"]]
    return out


def load_burst_links(paths: list[str | Path]) -> list[tuple[str, str]]:
    """Burst links (`path_a, path_b, sim`) from the given files, most similar first."""
    frames = []
    for f in paths:
        if not Path(f).exists():
            raise FileNotFoundError(f"burst-links file not found: {f}")
        frames.append(pd.read_csv(f))
    if not frames:
        return []
    d = pd.concat(frames, ignore_index=True).sort_values(
        ["sim", "path_a", "path_b"], ascending=[False, True, True], kind="stable")
    return list(zip(d["path_a"], d["path_b"], strict=True))


def _capped_link_groups(df: pd.DataFrame, pairs: list[tuple[str, str]],
                        max_share: float) -> tuple[pd.DataFrame, int]:
    """Merge groups along `pairs` (in the given order), skipping every link that would make a
    group larger than `max_share` of its species. Returns the frame and the number of skips."""
    size = df.groupby("group").size().to_dict()
    class_n = df.groupby("species").size().to_dict()
    group_of = dict(zip(df["path"], df["group"], strict=True))
    species_of = dict(zip(df["path"], df["species"], strict=True))
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    unknown = {p for pair in pairs for p in pair if p not in group_of}
    if unknown:
        raise ValueError(f"{len(unknown)} burst-link paths are not in the split frame (stale link "
                         f"file or changed exclude list?), e.g. {sorted(unknown)[0]}")
    skipped = 0
    for a, b in pairs:
        if species_of[a] != species_of[b]:
            continue
        ra, rb = find(group_of[a]), find(group_of[b])
        if ra == rb:
            continue
        if size[ra] + size[rb] > max_share * class_n[species_of[a]]:
            skipped += 1
            continue
        keep, drop = min(ra, rb), max(ra, rb)
        parent[drop] = keep
        size[keep] = size[ra] + size[rb]
    out = df.copy()
    out["group"] = [find(g) for g in out["group"]]
    return out, skipped


def fixed_split(manifest: pd.DataFrame, classes: list[str], excluded: set[str],
                split_seed: int, linked_pairs: list[tuple[str, str]] | None = None,
                capped_pairs: list[tuple[str, str]] | None = None,
                max_group_share: float = 0.10) -> pd.DataFrame:
    """Return the manifest minus excluded images with a `split` column (see module doc).

    `linked_pairs` (same-photo links) have their groups merged first, over the full manifest.
    `capped_pairs` (burst links, most similar first) are merged afterwards on the remaining
    images, skipping any link that would make a group larger than `max_group_share` of its
    species. Raises
    ValueError if an excluded path is not in the manifest, the known species differ from
    `classes`, any class is missing from a split, or a group would cross splits.
    """
    not_found = excluded - set(manifest["path"])
    if not_found:
        raise ValueError(f"{len(not_found)} excluded paths are not in the manifest "
                         f"(path format?), e.g. {sorted(not_found)[0]}")
    # Links are merged over ALL manifest rows before the excluded images are removed: a link
    # whose hub image was excluded must still join the remaining members of its cluster.
    df = _link_groups(manifest, linked_pairs) if linked_pairs else manifest
    df = df[~df["path"].isin(excluded)].reset_index(drop=True)
    skipped = 0
    if capped_pairs:
        df, skipped = _capped_link_groups(df, capped_pairs, max_group_share)
    is_unknown = df["role"].eq("unknown_test") if "role" in df.columns else df["species"].eq("")
    known = df[~is_unknown].reset_index(drop=True)
    unknown = df[is_unknown].copy()

    have, want = set(known["species"]), set(classes)
    if have != want:
        raise ValueError(f"known species differ from classes.yaml: only in manifest "
                         f"{sorted(have - want)}, only in classes {sorted(want - have)}")

    folds = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=split_seed)
    fold_of = pd.Series(-1, index=known.index)
    for k, (_, idx) in enumerate(folds.split(known, known["species"], known["group"])):
        fold_of.iloc[idx] = k
    known["split"] = fold_of.map(
        lambda k: "train" if k in TRAIN_FOLDS else ("val" if k in VAL_FOLDS else "test"))
    unknown["split"] = "unknown"
    out = pd.concat([known, unknown], ignore_index=True)

    check_split(out, classes)
    cols = ["path", "species", "source", "group", "role", "split"]
    out = out[cols].sort_values("path", kind="stable").reset_index(drop=True)
    out.attrs["burst_links_skipped"] = skipped
    return out


def mark_leaks(df: pd.DataFrame, manifest_paths: list[str], emb, threshold: float) -> pd.DataFrame:
    """Mark val/test images that have a train near copy (similarity >= `threshold`) as dropped.

    Adds `orig_split` (the split before the drop), `leak_sim` (nearest-train similarity, only
    for val/test images) and `group_leak` (kept val/test image whose group has a dropped image:
    the per-group drop sensitivity variant). Train and unknown images are untouched.
    """
    table = audit(df, manifest_paths, emb).set_index("path")["similarity"]
    out = df.copy()
    out["orig_split"] = out["split"]
    out["leak_sim"] = out["path"].map(table)
    leak = out["leak_sim"] >= threshold
    out.loc[leak, "split"] = DROPPED
    # sensitivity variant: kept val/test images that share a group with a dropped image
    out["group_leak"] = (out["group"].isin(set(out.loc[leak, "group"]))
                         & out["orig_split"].isin(["val", "test"]) & ~leak)
    return out


def validate_final(df: pd.DataFrame, classes: list[str]) -> None:
    """The checks `load_split` runs at training time, run before the split file is written."""
    dropped = df[df["split"] == DROPPED]
    if len(dropped):
        _check_dropped(df, dropped)
    check_split(df[df["split"] != DROPPED], classes)


def report(df: pd.DataFrame) -> str:
    """Markdown report: counts and percentages per split, per class and per source.

    Handles the optional `orig_split` column (images dropped as leaks). Percentages are of the
    class's known images before the drop, which is the split design; classes with val or test
    outside `BAND` are listed explicitly.
    """
    cols = [*SPLITS, DROPPED]
    design = df["orig_split"] if "orig_split" in df.columns else df["split"]
    known = df[df["split"] != "unknown"]
    kept = known[known["split"] != DROPPED]
    n_drop = int((df["split"] == DROPPED).sum())
    lines = ["# Split report", "",
             f"Known images: {len(known)}; used for train/val/test: {len(kept)}; dropped as "
             f"cross-split near copies: {n_drop}; unknown (test-only): "
             f"{int((df['split'] == 'unknown').sum())}.", "",
             "| split | images | % of known (before drop) | groups |", "|---|---|---|---|"]
    for s in cols:
        part = df[df["split"] == s]
        pct = ("" if s == "unknown" else
               f"{100 * int((design[df['split'] != 'unknown'] == s).sum()) / len(known):.1f}"
               if s != DROPPED else "")
        lines.append(f"| {s} | {len(part)} | {pct} | {part['group'].nunique()} |")
    cls = pd.crosstab(df["species"], df["split"]).reindex(columns=cols, fill_value=0)
    before = pd.crosstab(df["species"], design).reindex(columns=list(SPLITS), fill_value=0)
    lines += ["", "## Images per class", "",
              "Percentages are of the class's known images before the drop.", "",
              "| species | " + " | ".join(cols) + " | val % | test % |",
              "|---|" + "---|" * (len(cols) + 2)]
    flagged = []
    for sp, r in cls.iterrows():
        b = before.loc[sp]
        kn = b["train"] + b["val"] + b["test"]
        vp, tp = (100 * b["val"] / kn, 100 * b["test"] / kn) if kn else (float("nan"),) * 2
        vo, to = not BAND[0] <= vp <= BAND[1], not BAND[0] <= tp <= BAND[1]
        if kn and (vo or to):
            flagged.append((sp, vp, tp))
        row = " | ".join(str(int(r[s])) for s in cols)
        lines.append(f"| {sp} | {row} | " + (f"{vp:.1f}{' (!)' if vo else ''} | "
                     f"{tp:.1f}{' (!)' if to else ''} |" if kn else " |  |"))
    lines += ["", f"## Classes with val or test outside {BAND[0]:.0f}-{BAND[1]:.0f} % (!)", ""]
    lines += ([f"- {sp}: val {v:.1f} %, test {t:.1f} %" for sp, v, t in flagged]
              or ["- none"])
    big = df.groupby(["species", "group"]).size().groupby("species").max()
    lines += ["", "## Largest near-duplicate group per class (images; one group sits in one split)",
              "", "| species | largest group |", "|---|---|"]
    lines += [f"| {sp} | {int(v)} |" for sp, v in big.items()]
    src = pd.crosstab(df["source"], df["split"]).reindex(columns=cols, fill_value=0)
    lines += ["", "## Images per source dataset", "", "| source | " + " | ".join(cols) + " |",
              "|---|" + "---|" * len(cols)]
    for sp, r in src.iterrows():
        lines.append(f"| {sp} | " + " | ".join(str(int(r[s])) for s in cols) + " |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--manifest", default="data/processed/manifest.csv")
    ap.add_argument("--classes", default="ml/configs/classes.yaml")
    ap.add_argument("--exclude", default="ml/configs/exclude_images.csv")
    ap.add_argument("--no-exclude", action="store_true",
                    help="do not require/apply an exclude list (preview only)")
    ap.add_argument("--pairs", nargs="*", default=["ml/configs/cross_pair_decisions.csv"],
                    help="exported review decisions; keep_both pairs are put in one group "
                         "(every listed file must exist)")
    ap.add_argument("--links", nargs="*", default=["ml/configs/near_copy_links.csv"],
                    help="same-photo link files (embedding audit, burst rule): merged groups")
    ap.add_argument("--no-near-copy", action="store_true",
                    help="do not require the embedding audit's links (preview only)")
    ap.add_argument("--burst-links", nargs="*", default=["ml/configs/burst_links.csv"],
                    help="burst-rule link files (path_a, path_b, sim), merged with a size cap")
    ap.add_argument("--max-group-share", type=float, default=0.10,
                    help="a burst link is skipped if it would make a group larger than this "
                         "share of its class")
    ap.add_argument("--leak-threshold", type=float, default=0.98,
                    help="val/test images with a train image at least this similar are dropped")
    ap.add_argument("--embeddings", default="data/processed/embeddings/dinov2_s14.npz")
    ap.add_argument("--no-leak-drop", action="store_true",
                    help="do not drop cross-split near copies (preview only)")
    ap.add_argument("--split-seed", type=int, default=42)
    ap.add_argument("--out", default="data/processed/split.csv")
    ap.add_argument("--report", default="data/processed/report/split_report.md")
    ap.add_argument("--force", action="store_true", help="overwrite an existing split file")
    a = ap.parse_args(argv)

    out = Path(a.out)
    if out.exists() and not a.force:
        raise SystemExit(f"{out} exists: the split is made once. Use --force only on purpose.")
    manifest = pd.read_csv(a.manifest)
    excluded = set() if a.no_exclude else load_excluded(a.exclude)
    missing = [f for f in a.links if not Path(f).exists()]
    if missing and not a.no_near_copy:
        raise SystemExit(f"{missing} not found: run and apply the near-copy audit first "
                         f"(python -m ml.tools.near_copy_audit apply --threshold T) "
                         f"or pass --no-near-copy.")
    linked = load_linked_pairs([*a.pairs, *(f for f in a.links if Path(f).exists())])
    classes = load_classes(a.classes)
    df = fixed_split(manifest, classes, excluded, a.split_seed, linked,
                     load_burst_links(a.burst_links), a.max_group_share)
    skipped = df.attrs.get("burst_links_skipped", 0)
    if not a.no_leak_drop:
        emb = load_embeddings(a.embeddings, manifest["path"].tolist())
        df = mark_leaks(df, manifest["path"].tolist(), emb, a.leak_threshold)
    validate_final(df, classes)

    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False, lineterminator="\n", encoding="utf-8")
    Path(a.report).parent.mkdir(parents=True, exist_ok=True)
    Path(a.report).write_text(report(df), encoding="utf-8")
    meta = {"split_seed": a.split_seed, "n_folds": N_FOLDS, "n_excluded": len(excluded),
            "n_linked_pairs": len(linked), "versions": versions(),
            "manifest_sha256": sha256_file(a.manifest),
            "exclude_sha256": (None if a.no_exclude or not Path(a.exclude).exists()
                               else sha256_file(a.exclude)),
            "split_sha256": sha256_file(out),
            "dirty_tree": dirty_tree(),
            "code_sha256": {f: sha256_file(f) for f in CODE_FILES if Path(f).exists()},
            "args": {k: v for k, v in vars(a).items()},
            "link_sidecars": {str(f): json.loads(Path(str(f) + ".json").read_text(encoding="utf-8"))
                              for f in [*a.links, *a.burst_links]
                              if Path(str(f) + ".json").exists()},
            "input_sha256": {str(f): sha256_file(f) for f in
                             [a.classes, *a.pairs, *a.links, *a.burst_links]
                             if Path(f).exists()},
            "burst": {"files": a.burst_links, "max_group_share": a.max_group_share,
                      "links_skipped_by_cap": skipped},
            "leak_threshold": None if a.no_leak_drop else a.leak_threshold,
            "embeddings_sha256": None if a.no_leak_drop else sha256_file(a.embeddings),
            "counts": {s: int((df["split"] == s).sum()) for s in (*SPLITS, DROPPED)}}
    out.with_name("split_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"{len(df)} images -> {out}  {meta['counts']}\nreport -> {a.report}")


if __name__ == "__main__":
    main()

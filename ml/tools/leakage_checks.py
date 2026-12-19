"""Label-free leakage checks on a split, and the burst rule that follows from them.

`adjacency`: photos taken one after another have consecutive file numbers. For every image that
is val/test by design, are the images with file numbers within +-`window` in the same folder in
train more often than chance? Also: how similar (DINOv2, symmetric best view) are such neighbours
compared with random pairs from the same folder, and how many cross-split neighbour pairs reach a
given similarity.

`burst-links`: the proposed burst rule. Two images are in one burst if they are in the same
source folder, their file numbers differ by at most `window` and their DINOv2 similarity is at
least `min_sim`. A burst group is a complete-linkage clique (every pair qualifies), so it never
chains across a class (at most window + 1 images). The links are written for `make_split --links`.

`band`: review page of random val/test-to-train pairs in a similarity band.

    python -m ml.tools.leakage_checks adjacency
    python -m ml.tools.leakage_checks band --band 0.95 0.975
    python -m ml.tools.leakage_checks burst-links --out ml/configs/burst_links.csv
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

from ml.tools.leakage_audit import audit, band_page, load_embeddings, pair_similarity


def file_keys(paths: pd.Series) -> pd.DataFrame:
    """Folder and file number (last integer of the file name) of each path."""
    stems = paths.map(lambda p: os.path.splitext(os.path.basename(p))[0])
    num = stems.map(lambda s: int(m[-1]) if (m := re.findall(r"\d+", s)) else -1)
    return pd.DataFrame({"dir": paths.map(os.path.dirname), "num": num}, index=paths.index)


def adjacent_pairs(df: pd.DataFrame, window: int) -> pd.DataFrame:
    """Row-index pairs (i < j) in the same folder with 1 <= |file number difference| <= window."""
    keys = file_keys(df["path"])
    keys = keys[keys["num"] >= 0]
    rows = []
    for _, g in keys.groupby("dir"):
        by_num: dict[int, list[int]] = {}
        for idx, n in g["num"].items():
            by_num.setdefault(n, []).append(idx)
        for n, members in by_num.items():
            for d in range(1, window + 1):
                for i in members:
                    rows += [(i, j) for j in by_num.get(n + d, [])]
    return pd.DataFrame(rows, columns=["i", "j"])


def with_similarity(pairs: pd.DataFrame, df: pd.DataFrame, index: dict[str, int],
                    emb: np.ndarray) -> pd.DataFrame:
    """Add `sim` (symmetric best-view cosine) to row-index pairs of `df`."""
    ei = df.loc[pairs["i"], "path"].map(index).to_numpy()
    ej = df.loc[pairs["j"], "path"].map(index).to_numpy()
    out = pairs.copy()
    out["sim"] = pair_similarity(emb, ei, ej)
    return out


def burst_links(pairs: pd.DataFrame, df: pd.DataFrame, min_sim: float) -> pd.DataFrame:
    """Complete-linkage cliques of adjacent pairs with `sim >= min_sim` -> star links.

    Every member of a clique is linked to its first member (`path_a`, `path_b`, `sim`). Complete
    linkage cut at distance 1 - min_sim means every pair inside a group qualifies, so groups
    cannot chain.
    """
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform

    ok = pairs[pairs["sim"] >= min_sim]
    parent: dict[int, int] = {}

    def find(x: int) -> int:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, j in zip(ok["i"], ok["j"], strict=True):
        parent[find(i)] = find(j)
    comps: dict[int, list[int]] = {}
    for x in list(parent):
        comps.setdefault(find(x), []).append(x)
    sim = {(min(i, j), max(i, j)): s for i, j, s in zip(ok["i"], ok["j"], ok["sim"], strict=True)}
    links = []
    for members in comps.values():
        members = sorted(members)
        n = len(members)
        dist = np.ones((n, n))
        np.fill_diagonal(dist, 0.0)
        for a in range(n):
            for b in range(a + 1, n):
                s = sim.get((members[a], members[b]))
                if s is not None:
                    dist[a, b] = dist[b, a] = max(1.0 - s, 0.0)
        lab = fcluster(linkage(squareform(dist, checks=False), method="complete"),
                       t=1.0 - min_sim + 1e-9, criterion="distance")
        for c in set(lab):
            grp = [members[k] for k in range(n) if lab[k] == c]
            links += [(df.loc[grp[0], "path"], df.loc[g, "path"],
                       sim[(min(grp[0], g), max(grp[0], g))]) for g in grp[1:]]
    return pd.DataFrame(links, columns=["path_a", "path_b", "sim"])


def adjacency_report(split: pd.DataFrame, emb: np.ndarray, index: dict[str, int],
                     window: int = 3, seed: int = 0) -> tuple[str, pd.DataFrame]:
    """Markdown report and the cross-split adjacent pairs (with similarity)."""
    df = split[split["role"] == "class"].reset_index(drop=True)
    design = df["orig_split"] if "orig_split" in df.columns else df["split"]
    df["design"] = design
    pairs = with_similarity(adjacent_pairs(df, window), df, index, emb)
    pairs["di"] = df.loc[pairs["i"], "design"].to_numpy()
    pairs["dj"] = df.loc[pairs["j"], "design"].to_numpy()
    pairs["source"] = df.loc[pairs["i"], "source"].to_numpy()
    pairs["species"] = df.loc[pairs["i"], "species"].to_numpy()
    pairs["cross"] = pairs["di"] != pairs["dj"]
    ev = pairs[pairs["di"].isin(["val", "test"]) | pairs["dj"].isin(["val", "test"])]
    dirs = file_keys(df["path"])["dir"]
    train_share = df.groupby(dirs)["design"].apply(lambda s: (s == "train").mean())
    design_of, source_of = df["design"].to_numpy(), df["source"].to_numpy()
    rows = []
    for r in ev.itertuples():       # one slot per (val/test image, neighbour) direction
        for a, b in ((r.i, r.j), (r.j, r.i)):
            if design_of[a] in ("val", "test"):
                rows.append((source_of[a], design_of[b] == "train", train_share[dirs[a]]))
    slots = pd.DataFrame(rows, columns=["source", "partner_train", "expected"])
    per_src = slots.groupby("source").agg(slots=("partner_train", "size"),
                                          observed=("partner_train", "mean"),
                                          expected=("expected", "mean")).round(3)

    rng = np.random.default_rng(seed)
    ctrl = []
    for _, g in file_keys(df["path"]).groupby("dir"):
        idx = g.index.to_numpy()
        num = g["num"].to_numpy()
        for _ in range(min(len(idx), 300)):
            a, b = rng.choice(len(idx), size=2, replace=False)
            if abs(num[a] - num[b]) > 50:
                ctrl.append((idx[a], idx[b]))
    ctrl = with_similarity(pd.DataFrame(ctrl, columns=["i", "j"]), df, index, emb)
    cross_hi = pairs[pairs["cross"] & (pairs["sim"] >= 0.95)]
    img_hi = set(cross_hi.loc[cross_hi["di"].isin(["val", "test"]), "i"]) | set(
        cross_hi.loc[cross_hi["dj"].isin(["val", "test"]), "j"])
    in_group = pairs["i"].map(df["group"]) == pairs["j"].map(df["group"])
    lines = [
        f"# Adjacency check (file numbers within +-{window}, same folder)", "",
        f"Adjacent pairs: {len(pairs)}; involving a val/test image: {len(ev)}; "
        f"already in one group: {int(in_group.sum())}.", "",
        "## Are the neighbours of val/test images in train more often than chance?", "",
        "`observed` = share of neighbour slots whose partner is a train image; `expected` = train "
        "share of the folder (what independent assignment would give).", "",
        per_src.to_markdown(), "",
        f"All sources: observed {slots['partner_train'].mean():.3f}, expected "
        f"{slots['expected'].mean():.3f} ({len(slots)} slots).", "",
        "## Are adjacent photos similar?", "",
        "| pairs | n | median sim | share >= 0.95 | share >= 0.975 |", "|---|---|---|---|---|",
        f"| adjacent (+-{window}) | {len(pairs)} | {pairs['sim'].median():.3f} | "
        f"{(pairs['sim'] >= 0.95).mean():.3f} | {(pairs['sim'] >= 0.975).mean():.3f} |",
        f"| random, same folder, > 50 apart | {len(ctrl)} | {ctrl['sim'].median():.3f} | "
        f"{(ctrl['sim'] >= 0.95).mean():.3f} | {(ctrl['sim'] >= 0.975).mean():.3f} |", "",
        "## Cross-split adjacent pairs", "",
        f"Adjacent pairs in different splits: {int(pairs['cross'].sum())}; with similarity "
        f">= 0.95: {len(cross_hi)} ({len(img_hi)} val/test images involved); >= 0.975: "
        f"{int((cross_hi['sim'] >= 0.975).sum())}.", "",
        "By class (cross-split, sim >= 0.95):", "",
        cross_hi.groupby("species").size().sort_values(ascending=False).to_frame("pairs").to_markdown(),
        ""]
    return "\n".join(lines), cross_hi


def main(argv: list[str] | None = None) -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("command", choices=["adjacency", "band", "burst-links"])
    ap.add_argument("--split", default="data/processed/split.csv")
    ap.add_argument("--exclude", default="ml/configs/exclude_images.csv")
    ap.add_argument("--manifest", default="data/processed/manifest.csv")
    ap.add_argument("--embeddings", default="data/processed/embeddings/dinov2_s14.npz")
    ap.add_argument("--root", default=".")
    ap.add_argument("--window", type=int, default=3)
    ap.add_argument("--min-sim", type=float, default=0.95)
    ap.add_argument("--band", type=float, nargs=2, default=[0.95, 0.975], metavar=("LO", "HI"))
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)

    manifest = pd.read_csv(a.manifest)
    emb = load_embeddings(a.embeddings, manifest["path"].tolist())
    index = {p: i for i, p in enumerate(manifest["path"])}
    split = pd.read_csv(a.split) if a.command != "burst-links" else None
    if a.command == "adjacency":
        text, cross = adjacency_report(split, emb, index, a.window, a.seed)
        out = Path(a.out or "data/processed/report/leakage_audit/adjacency.md")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        cross.to_csv(out.with_name("adjacent_cross_split_pairs.csv"), index=False)
        print(text)
    elif a.command == "band":
        table = audit(split, manifest["path"].tolist(), emb)
        lo, hi = a.band
        out = Path(a.out or f"data/processed/review/leak_band_{lo}_{hi}.html")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(band_page(table, lo, hi, a.n, a.seed, Path(a.root)), encoding="utf-8")
        print(f"{int(((table['similarity'] >= lo) & (table['similarity'] < hi)).sum())} images in "
              f"the band; {a.n} random pairs -> {out}")
    else:
        ex = set(pd.read_csv(a.exclude)["path"]) if Path(a.exclude).exists() else set()
        df = manifest[(manifest["role"] == "class") & ~manifest["path"].isin(ex)]
        df = df.reset_index(drop=True)
        links = burst_links(with_similarity(adjacent_pairs(df, a.window), df, index, emb), df,
                            a.min_sim)
        out = Path(a.out or "ml/configs/burst_links.csv")
        out.parent.mkdir(parents=True, exist_ok=True)
        links.to_csv(out, index=False, lineterminator="\n")
        sidecar = {"rule": "same folder, file numbers within +-window, symmetric DINOv2 "
                           "similarity >= min_sim, complete-linkage cliques",
                   "window": a.window, "min_sim": a.min_sim, "links": len(links),
                   "excluded_images": len(ex),
                   "embeddings_sha256": hashlib.sha256(Path(a.embeddings).read_bytes()).hexdigest()}
        Path(str(out) + ".json").write_text(json.dumps(sidecar, indent=2), encoding="utf-8")
        print(f"{len(links)} burst links -> {out}")


if __name__ == "__main__":
    main()

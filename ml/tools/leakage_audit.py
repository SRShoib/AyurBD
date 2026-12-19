# ruff: noqa: E501  (embedded HTML template)
"""Leakage audit of the fixed split: how close is every val/test image to the train split?

For each val and test image: the cosine similarity of its DINOv2 ViT-S/14 embedding to the most
similar train image, best over the 8 flip/rotation views, symmetric (the same definition as
`near_copy_audit.find_pairs`; embeddings are re-normalised after loading). Writes the per-image table, a histogram (300 dpi) and a
review page with the highest pairs. Nothing here is used to change the split.

    python -m ml.tools.leakage_audit
"""

from __future__ import annotations

import argparse
import html
from pathlib import Path

import numpy as np
import pandas as pd

from ml.tools.near_copy_audit import TRANSFORMS, load_embeddings
from ml.tools.review_cross_pairs import thumbnail_b64

THUMB = 300
BLUE, ORANGE, INK, INK2 = "#257de0", "#f47230", "#191919", "#666666"


def pair_similarity(emb: np.ndarray, i: np.ndarray, j: np.ndarray) -> np.ndarray:
    """Symmetric best-view cosine similarity of image pairs (i[k], j[k]).

    Maximum over the 8 flip/rotation views of either image against the other one's identity view
    (the same definition as `near_copy_audit.find_pairs`).
    """
    i, j = np.asarray(i), np.asarray(j)
    a = np.einsum("ekd,kd->ek", emb[:, i], emb[0, j])
    b = np.einsum("ekd,kd->ek", emb[:, j], emb[0, i])
    return np.maximum(a.max(axis=0), b.max(axis=0))


def nearest_train(emb: np.ndarray, query_idx: np.ndarray, train_idx: np.ndarray,
                  chunk: int = 512) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For each query image: best similarity, index (into `train_idx`) and view of the match.

    `emb` is [views, images, dim] (unit vectors). Symmetric, as in `near_copy_audit.find_pairs`:
    the best of (query identity vs every view of the train image) and (every view of the query
    vs the train identity). The returned view number is 0-7 for the first case and 8 + view for
    the second.
    """
    q0 = emb[0][query_idx]
    t0 = emb[0][train_idx]
    best = np.full(len(query_idx), -2.0, dtype=np.float32)
    arg = np.zeros(len(query_idx), dtype=np.int64)
    var = np.zeros(len(query_idx), dtype=np.int64)

    def consider(q: np.ndarray, tr: np.ndarray, label: int) -> None:
        for s in range(0, len(q), chunk):
            sim = q[s:s + chunk] @ tr.T
            j = sim.argmax(axis=1)
            v = sim[np.arange(len(j)), j]
            better = v > best[s:s + chunk]
            best[s:s + chunk][better] = v[better]
            arg[s:s + chunk][better] = j[better]
            var[s:s + chunk][better] = label

    for t in range(emb.shape[0]):
        consider(q0, emb[t][train_idx], t)
        if t:
            consider(emb[t][query_idx], t0, 8 + t)
    return best, arg, var


def view_name(v: int) -> str:
    """Name of the view that matched: a train-image view, or `query:<view>` for a query view."""
    return TRANSFORMS[v] if v < 8 else f"query:{TRANSFORMS[v - 8]}"


def audit(split: pd.DataFrame, manifest_paths: list[str], emb: np.ndarray) -> pd.DataFrame:
    """Per-image table for every val/test image (see the module docstring).

    If the split has `orig_split` (images dropped as leaks), every image that was val/test before
    the drop is included, with `dropped` = True for the dropped ones.
    """
    index = {p: i for i, p in enumerate(manifest_paths)}
    design = split["orig_split"] if "orig_split" in split.columns else split["split"]
    train = split[split["split"] == "train"].reset_index(drop=True)
    ev = split[design.isin(["val", "test"])].reset_index(drop=True)
    ev_design = design[design.isin(["val", "test"])].reset_index(drop=True)
    best, arg, var = nearest_train(emb, ev["path"].map(index).to_numpy(),
                                   train["path"].map(index).to_numpy())
    near = train.iloc[arg].reset_index(drop=True)
    return pd.DataFrame({
        "path": ev["path"], "split": ev_design, "species": ev["species"], "source": ev["source"],
        "group": ev["group"], "nearest_train": near["path"], "nearest_species": near["species"],
        "nearest_source": near["source"], "nearest_group": near["group"],
        "similarity": best, "transform": [view_name(v) for v in var],
        "same_species": ev["species"].to_numpy() == near["species"].to_numpy(),
        "dropped": (ev["split"] == "dropped_leak").to_numpy()})


def unknown_vs_train(split: pd.DataFrame, manifest_paths: list[str], emb: np.ndarray) -> pd.DataFrame:
    """Nearest train image of every unknown-class image (is the open-set class really unseen?)."""
    index = {p: i for i, p in enumerate(manifest_paths)}
    train = split[split["split"] == "train"].reset_index(drop=True)
    unk = split[split["split"] == "unknown"].reset_index(drop=True)
    best, arg, _ = nearest_train(emb, unk["path"].map(index).to_numpy(),
                                 train["path"].map(index).to_numpy())
    return pd.DataFrame({"path": unk["path"], "species": unk["species"],
                         "nearest_train": train["path"].iloc[arg].to_numpy(),
                         "nearest_species": train["species"].iloc[arg].to_numpy(),
                         "similarity": best})


def histogram(df: pd.DataFrame, out: Path, threshold: float | None) -> Path:
    """Validation and test rows; with dropped images also a before | after column. 300 dpi PNG."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    two = bool(df["dropped"].any())
    views = [("Before the drop", df), ("After the drop", df[~df["dropped"]])] if two else [("", df)]
    bins = np.arange(np.floor(df["similarity"].min() * 50) / 50, 1.0001 + 0.01, 0.01)
    fig, axes = plt.subplots(2, len(views), figsize=(7.2 * len(views) * (0.8 if two else 1), 6.0),
                             sharex=True, sharey=True, squeeze=False)
    for c, (title, d) in enumerate(views):
        for ax, (name, colour) in zip(axes[:, c], [("val", BLUE), ("test", ORANGE)], strict=True):
            s = d.loc[d["split"] == name, "similarity"]
            ax.hist(s, bins=bins, color=colour, edgecolor="white", linewidth=0.8)
            if threshold is not None:
                ax.axvline(threshold, color=INK2, lw=1, ls="--")
            ax.set_yscale("log")
            if c == 0:
                ax.set_ylabel("Images (log scale)", color=INK)
            ax.text(0.015, 0.9, f"{'Validation' if name == 'val' else 'Test'} (n = {len(s)}), "
                    f"median {s.median():.3f}, max {s.max():.3f}", transform=ax.transAxes,
                    color=INK, va="top", fontsize=10)
            ax.grid(axis="y", color="#e6e6e6", lw=0.8)
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
        if title:
            axes[0, c].set_title(title, color=INK, fontsize=11, loc="left")
        axes[1, c].set_xlabel("Cosine similarity to the most similar train image\n"
                              "(DINOv2, best of 8 flips/rotations)", color=INK)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def pairs_page(rows: pd.DataFrame, title: str, intro: str, root: Path) -> str:
    """Review page: each row of `rows` as validation/test image | its most similar train image."""
    cards = []
    for i, r in enumerate(rows.itertuples(), 1):
        def fig(tag: str, path: str, sp: str, src: str) -> str:
            return (f'<figure><img src="data:image/jpeg;base64,{thumbnail_b64(root / path, THUMB)}">'
                    f"<figcaption><b>{tag}: {html.escape(sp)}</b> ({html.escape(src)})<br>"
                    f"<small>{html.escape(Path(path).name)}</small></figcaption></figure>")
        cards.append(
            f"<section><h3>#{i} &middot; similarity {r.similarity:.4f} ({r.transform}) &middot; "
            f"{'same' if r.same_species else 'DIFFERENT'} species</h3><div class='pair'>"
            f"{fig(r.split, r.path, r.species, r.source)}"
            f"{fig('nearest train', r.nearest_train, r.nearest_species, r.nearest_source)}"
            f"</div></section>")
    return f"""<!doctype html><html><head><meta charset="utf-8"><title>{html.escape(title)}</title>
<style>body{{font-family:system-ui,sans-serif;margin:16px;background:#f4f4f2}}
section{{background:#fff;margin:10px 0;padding:8px 14px;border-radius:6px}}
.pair{{display:flex;gap:16px;flex-wrap:wrap}} figure{{margin:0;max-width:{THUMB}px}}
img{{max-width:100%;border:1px solid #ccc}} figcaption{{font-size:13px}}</style></head><body>
<h2>{html.escape(title)}</h2><p>{html.escape(intro)}</p>{''.join(cards)}</body></html>"""


def top_page(df: pd.DataFrame, n: int, root: Path) -> str:
    """The `n` highest val/test-to-train pairs."""
    return pairs_page(df.sort_values("similarity", ascending=False).head(n),
                      f"The {n} validation/test images most similar to a train image",
                      "Left: the validation/test image. Right: its most similar train image. "
                      "Different groups by construction.", root)


def band_page(df: pd.DataFrame, lo: float, hi: float, n: int, seed: int, root: Path) -> str:
    """`n` random pairs with `lo` <= similarity < `hi` (to confirm they are different leaves)."""
    band = df[(df["similarity"] >= lo) & (df["similarity"] < hi)]
    pick = band.sample(n=min(n, len(band)), random_state=seed).sort_values(
        "similarity", ascending=False)
    return pairs_page(pick, f"{len(pick)} random pairs with similarity in [{lo}, {hi})",
                      f"{len(band)} validation/test images fall in this band; these {len(pick)} "
                      f"were drawn at random (seed {seed}). Left: val/test image, right: nearest "
                      "train image. Are they different leaves?", root)


def main(argv: list[str] | None = None) -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--split", default="data/processed/split.csv")
    ap.add_argument("--manifest", default="data/processed/manifest.csv")
    ap.add_argument("--embeddings", default="data/processed/embeddings/dinov2_s14.npz")
    ap.add_argument("--root", default=".")
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--band", type=float, nargs=2, default=[0.975, 0.98], metavar=("LO", "HI"),
                    help="similarity band for the random-pairs page")
    ap.add_argument("--band-n", type=int, default=20)
    ap.add_argument("--band-seed", type=int, default=0)
    ap.add_argument("--threshold", type=float, default=0.98, help="drop threshold, drawn on the histogram")
    ap.add_argument("--out-dir", default="data/processed/report/leakage_audit")
    ap.add_argument("--figure", default="reports/figures/phase3/leakage_audit_histogram.png")
    a = ap.parse_args(argv)

    manifest = pd.read_csv(a.manifest)
    emb = load_embeddings(a.embeddings, manifest["path"].tolist())
    df = audit(pd.read_csv(a.split), manifest["path"].tolist(), emb)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "nearest_train.csv", index=False, lineterminator="\n")
    (out / "top_pairs.html").write_text(top_page(df, a.top, Path(a.root)), encoding="utf-8")
    split_df = pd.read_csv(a.split)
    unk = unknown_vs_train(split_df, manifest["path"].tolist(), emb)
    unk.to_csv(out / "unknown_vs_train.csv", index=False, lineterminator="\n")
    if len(unk):
        top = unk["nearest_species"].value_counts().head(3).to_dict()
        print(f"unknown (n={len(unk)}) vs train: median {unk['similarity'].median():.3f}, "
              f"max {unk['similarity'].max():.3f}, >= 0.95: {int((unk['similarity'] >= 0.95).sum())}; "
              f"nearest train species: {top}")
    lo, hi = a.band
    (out / "band_pairs.html").write_text(
        band_page(df, lo, hi, a.band_n, a.band_seed, Path(a.root)), encoding="utf-8")
    histogram(df, Path(a.figure), a.threshold)
    for name, g in df.groupby("split"):
        s = g["similarity"]
        print(f"{name}: n={len(g)}  median {s.median():.3f}  p99 {s.quantile(.99):.3f}  max {s.max():.3f}  "
              f">= {a.threshold}: {int((s >= a.threshold).sum())}  >= 0.95: {int((s >= 0.95).sum())}")
    print(f"table + page -> {out}; figure -> {a.figure}")


if __name__ == "__main__":
    main()

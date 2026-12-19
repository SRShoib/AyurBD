# ruff: noqa: E501  (embedded HTML template)
"""Decide the cross-species near-copy pairs with a fixed rule (no visual judgment).

Rule (set by the researcher, 2026-12-06):

a. Default: remove BOTH images of every pair.
b. Exception, only if removing both would cost any class more than `max_loss` (3 %) of its
   images: every pair that involves such a class gets a label vote instead. For each image take
   its `k` (10) nearest DINOv2 neighbours (cosine, identity view) among labelled images of the
   SAME source dataset, excluding both images of the pair. An image "votes" for a label if at
   least `min_votes` (8) of the `k` neighbours carry it. If exactly one of the two labels of the
   pair is voted for (by one image or by both), the image carrying that label is kept and the
   other removed. Otherwise (no vote, both labels voted for, or a vote for a third label) both
   are removed.

The loss that triggers (b) is the number of distinct images that (a) would remove from a class,
divided by the number of images of that class in the manifest.

    python -m ml.tools.cross_pair_rule
"""

from __future__ import annotations

import argparse
import html
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from ml.tools.review_cross_pairs import select_pairs, thumbnail_b64

THUMB = 300


def class_loss(pairs: pd.DataFrame, manifest: pd.DataFrame) -> pd.DataFrame:
    """Images removed per species if every pair is removed in full (distinct images)."""
    gone: dict[str, str] = {}
    for r in pairs.itertuples():
        gone[r.path_a] = r.species_a
        gone[r.path_b] = r.species_b
    lost = pd.Series(Counter(gone.values()), name="lost", dtype=int)
    size = manifest.groupby("species").size().rename("images")
    out = pd.concat([size, lost], axis=1).fillna(0).astype({"lost": int})
    out["share"] = out["lost"] / out["images"]
    return out.sort_values("share", ascending=False)


def neighbour_votes(path: str, partner: str, emb: np.ndarray, manifest: pd.DataFrame,
                    index: dict[str, int], k: int) -> Counter:
    """Labels of the `k` nearest labelled same-source neighbours of `path` (not the pair itself)."""
    row = manifest.iloc[index[path]]
    pool = manifest[(manifest["source"] == row["source"]) & (manifest["role"] == "class")
                    & ~manifest["path"].isin([path, partner])]
    sims = emb[pool.index.to_numpy()] @ emb[index[path]]
    top = np.argsort(-sims, kind="stable")[:k]
    return Counter(pool["species"].to_numpy()[top])


def vote_decision(sp_a: str, sp_b: str, votes_a: Counter, votes_b: Counter,
                  min_votes: int) -> tuple[str, str]:
    """(decision, reason) from the two neighbour counts; see the module docstring."""
    def top(c: Counter) -> str | None:
        if not c:
            return None
        label, n = c.most_common(1)[0]
        return label if n >= min_votes else None

    ta, tb = top(votes_a), top(votes_b)
    voted = {t for t in (ta, tb) if t is not None}
    if not voted:
        return "remove_both", "label vote: no label has enough neighbour votes"
    if len(voted) > 1:
        return "remove_both", f"label vote conflict: {sorted(voted)}"
    label = voted.pop()
    if label == sp_a:
        return "remove_b", f"label vote: {label}"
    if label == sp_b:
        return "remove_a", f"label vote: {label}"
    return "remove_both", f"label vote for a third label: {label}"


def decide(pairs: pd.DataFrame, manifest: pd.DataFrame, emb: np.ndarray,
           max_loss: float = 0.03, k: int = 10, min_votes: int = 8) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply the rule. Returns (decisions, class_loss table with a `protected` flag)."""
    manifest = manifest.reset_index(drop=True)
    index = {p: i for i, p in enumerate(manifest["path"])}
    loss = class_loss(pairs, manifest)
    loss["protected"] = loss["share"] > max_loss
    protected = set(loss.index[loss["protected"]])
    rows = []
    for r in pairs.itertuples():
        base = {"path_a": r.path_a, "path_b": r.path_b, "species_a": r.species_a,
                "species_b": r.species_b, "decided_by": "rule"}
        if {r.species_a, r.species_b} & protected:
            va = neighbour_votes(r.path_a, r.path_b, emb, manifest, index, k)
            vb = neighbour_votes(r.path_b, r.path_a, emb, manifest, index, k)
            dec, why = vote_decision(r.species_a, r.species_b, va, vb, min_votes)
            rows.append({**base, "decision": dec, "reason": why,
                         "votes_a": dict(va.most_common(3)), "votes_b": dict(vb.most_common(3)),
                         "exception": True})
        else:
            rows.append({**base, "decision": "remove_both",
                         "reason": "default: both images removed",
                         "votes_a": {}, "votes_b": {}, "exception": False})
    return pd.DataFrame(rows), loss


def removed_images(dec: pd.DataFrame) -> dict[str, str]:
    """path -> species for every image the decisions remove (an image in two pairs counts once;
    a path removed by one pair is removed, whatever another pair says)."""
    out: dict[str, str] = {}
    for r in dec.itertuples():
        if r.decision in ("remove_a", "remove_both"):
            out[r.path_a] = r.species_a
        if r.decision in ("remove_b", "remove_both"):
            out[r.path_b] = r.species_b
    return out


def loss_after(dec: pd.DataFrame, manifest: pd.DataFrame) -> pd.DataFrame:
    """Images lost per species under the actual decisions."""
    gone = Counter(removed_images(dec).values())
    out = manifest.groupby("species").size().rename("images").to_frame()
    out["lost"] = pd.Series(gone).reindex(out.index).fillna(0).astype(int)
    out["share"] = out["lost"] / out["images"]
    return out.sort_values("share", ascending=False)


def render_exceptions(dec: pd.DataFrame, manifest: pd.DataFrame, root: Path) -> str:
    """Review page of the vote pairs only: both photos, labels, neighbour votes, decision."""
    src = manifest.set_index("path")["source"]
    cards = []
    for i, r in enumerate(dec[dec["exception"]].itertuples(), 1):
        def fig(side: str, path: str, sp: str, votes: dict) -> str:
            return (f'<figure><img src="data:image/jpeg;base64,{thumbnail_b64(root / path, THUMB)}">'
                    f"<figcaption><b>{side}: {html.escape(sp)}</b> ({html.escape(src[path])})<br>"
                    f"top-3 neighbour labels: {html.escape(str(votes))}<br>"
                    f"<small>{html.escape(Path(path).name)}</small></figcaption></figure>")
        cards.append(f'<section><h3>#{i} &middot; decision: <b>{r.decision}</b> &middot; '
                     f"{html.escape(r.reason)}</h3><div class='pair'>"
                     f"{fig('A', r.path_a, r.species_a, r.votes_a)}"
                     f"{fig('B', r.path_b, r.species_b, r.votes_b)}</div></section>")
    return f"""<!doctype html><html><head><meta charset="utf-8"><title>Cross-pair rule: vote pairs</title>
<style>body{{font-family:system-ui,sans-serif;margin:16px;background:#f4f4f2}}
section{{background:#fff;margin:10px 0;padding:8px 14px;border-radius:6px}}
.pair{{display:flex;gap:16px;flex-wrap:wrap}} figure{{margin:0;max-width:{THUMB}px}}
img{{max-width:100%;border:1px solid #ccc}} figcaption{{font-size:13px}}</style></head><body>
<h2>{len(cards)} pairs decided by the label vote</h2>
<p>Rule: 10 nearest DINOv2 neighbours (same source, pair excluded); a label needs 8 of 10.</p>
{''.join(cards)}</body></html>"""


def main(argv: list[str] | None = None) -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--duplicates", default="data/processed/duplicates.csv")
    ap.add_argument("--manifest", default="data/processed/manifest.csv")
    ap.add_argument("--embeddings", default="data/processed/embeddings/dinov2_s14.npz")
    ap.add_argument("--max-distance", type=int, default=2)
    ap.add_argument("--max-loss", type=float, default=0.03)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--min-votes", type=int, default=8)
    ap.add_argument("--root", default=".")
    ap.add_argument("--out", default="ml/configs/cross_pair_decisions.csv")
    ap.add_argument("--page", default="data/processed/review/cross_pair_rule_exceptions.html")
    a = ap.parse_args(argv)

    manifest = pd.read_csv(a.manifest)
    z = np.load(a.embeddings, allow_pickle=True)
    if not (z["paths"] == manifest["path"].to_numpy()).all():
        raise SystemExit("embeddings and manifest are not aligned; rerun the near-copy audit")
    emb = z["emb"][0]                         # identity view
    pairs = select_pairs(pd.read_csv(a.duplicates), a.max_distance)
    dec, before = decide(pairs, manifest, emb, a.max_loss, a.k, a.min_votes)
    after = loss_after(dec, manifest)

    cols = ["path_a", "path_b", "species_a", "species_b", "decision", "reason", "decided_by"]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    dec[cols].to_csv(a.out, index=False, lineterminator="\n", encoding="utf-8")
    Path(a.page).parent.mkdir(parents=True, exist_ok=True)
    Path(a.page).write_text(render_exceptions(dec, manifest, Path(a.root)), encoding="utf-8")

    print(f"{len(dec)} pairs -> {a.out}")
    print(dec["decision"].value_counts().to_string())
    print(f"vote pairs: {int(dec['exception'].sum())}, default pairs: {int((~dec['exception']).sum())}")
    print("\nclass loss if every pair were removed in full (protected = above "
          f"{a.max_loss:.0%}):")
    print(before[before["lost"] > 0].round(4).to_string())
    print("\nimages lost per class under the actual decisions:")
    print(after[after["lost"] > 0].round(4).to_string())
    print(f"total images removed: {int(after['lost'].sum())}; exception page -> {a.page}")


if __name__ == "__main__":
    main()

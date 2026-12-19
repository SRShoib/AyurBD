"""Embedding-based near-copy audit (DINOv2 ViT-S/14), run before the fixed split is made.

Perceptual hashes (phash) miss flipped, rotated, re-cropped or re-encoded copies, so the
manifest groups are only a lower bound. This tool embeds every manifest image with DINOv2
ViT-S/14 and finds, for each image, its nearest neighbours under the best of the 8 flip/rotation
variants (the dihedral group). Cosine similarity of the CLS embeddings is the score.

Workflow (the threshold is the researcher's decision; nothing is applied automatically):

    python -m ml.tools.near_copy_audit run                  # embed, pairs, threshold page
    python -m ml.tools.near_copy_audit apply --threshold T  # after the researcher chose T

`run` writes `data/processed/review/near_copy_threshold.html`: per similarity bin, the number of
new pairs (same species / cross species) and example pairs side by side, plus a table of how
many images would be merged and how large the biggest merged group becomes at each threshold.

Two ways to turn "similar enough" pairs into groups are shown side by side:
  * `single`  : every same-species pair >= T is linked and groups are the connected components.
                Simple, but chains: A~B and B~C put A and C together even if A and C differ.
  * `average` : per species, hierarchical clustering with average linkage, cut at similarity T:
                a group is a set of images whose *average* pairwise similarity is >= T, so
                bursts of one leaf are merged and chains are not.

`apply` then
  * same-species links (method `--linkage`) -> `ml/configs/near_copy_links.csv` (groups merged by
    `make_split`, so they always land in the same split), and
  * cross-species pairs >= T (minus pairs already in the phash review) -> a review page
    `data/processed/review/near_copy_cross_pairs.html` like the 77-pair one; its exported CSV goes
    to `ml/configs/near_copy_cross_decisions.csv`.
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from ml.tools.review_cross_pairs import _card, render

MODEL = "vit_small_patch14_dinov2.lvd142m"
TRANSFORMS = ["id", "rot90", "rot180", "rot270", "flipH", "flipH+rot90", "flipH+rot180",
              "flipH+rot270"]
BINS = [1.01, 0.99, 0.98, 0.97, 0.96, 0.95, 0.94, 0.92, 0.90, 0.88, 0.85, 0.80]
THRESHOLDS = [0.99, 0.985, 0.98, 0.975, 0.97, 0.965, 0.96, 0.95, 0.94, 0.92, 0.90]


# ---- embedding ---------------------------------------------------------------------------

def normalise(emb: np.ndarray) -> np.ndarray:
    """float32 copy with every embedding scaled to unit length (the cache stores float16)."""
    out = emb.astype(np.float32)
    out /= np.maximum(np.linalg.norm(out, axis=-1, keepdims=True), 1e-12)
    return out


def load_embeddings(path: str | Path, manifest_paths: list[str]) -> np.ndarray:
    """Cached DINOv2 embeddings [8, N, D], unit-normalised, checked against the manifest order."""
    z = np.load(path, allow_pickle=True)
    if list(z["paths"]) != list(manifest_paths):
        raise SystemExit("embeddings and manifest are not aligned; rerun the near-copy audit")
    return normalise(z["emb"])


def dihedral(x, t: int):
    """Variant `t` (0-7) of an image batch [B, C, H, W]: t%4 quarter turns, t>=4 mirrored first."""
    import torch

    if t >= 4:
        x = torch.flip(x, dims=[3])
    return torch.rot90(x, t % 4, dims=[2, 3])


class _Images:
    """Dataset yielding the letterboxed, normalised image tensor (JPEG draft mode: fast decode)."""

    def __init__(self, paths: list[str], root: Path, size: int):
        from torchvision import transforms as T

        from ayurleaf.preprocess import letterbox

        self.paths, self.root, self.size, self.letterbox = paths, root, size, letterbox
        self.tf = T.Compose([T.ToTensor(), T.Normalize((0.485, 0.456, 0.406),
                                                       (0.229, 0.224, 0.225))])

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int):
        with Image.open(self.root / self.paths[i]) as im:
            im.draft("RGB", (self.size * 2, self.size * 2))
            img = ImageOps.exif_transpose(im).convert("RGB")
        return self.tf(self.letterbox(img, self.size))


def embed(paths: list[str], root: Path, batch: int = 128, workers: int = 4,
          size: int = 224) -> np.ndarray:
    """L2-normalised DINOv2 CLS embeddings of all 8 dihedral variants: [8, N, D] float32."""
    import timm
    import torch
    from torch.utils.data import DataLoader

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = timm.create_model(MODEL, pretrained=True, num_classes=0, img_size=size).to(dev).eval()
    loader = DataLoader(_Images(paths, root, size), batch_size=batch, num_workers=workers,
                        shuffle=False)
    out = [[] for _ in TRANSFORMS]
    with torch.no_grad(), torch.autocast(device_type=dev.type, enabled=dev.type == "cuda"):
        for k, x in enumerate(loader):
            x = x.to(dev, non_blocking=True)
            for t in range(8):
                e = net(dihedral(x, t)).float()
                out[t].append(torch.nn.functional.normalize(e, dim=1).cpu())
            if k % 20 == 0:
                print(f"  embedded {min((k + 1) * batch, len(paths))}/{len(paths)}", flush=True)
    return np.stack([torch.cat(o).numpy() for o in out])


# ---- neighbour search -------------------------------------------------------------------------

def find_pairs(emb: np.ndarray, k: int = 10, min_sim: float = 0.75,
               block: int = 512) -> pd.DataFrame:
    """Nearest neighbours under the best dihedral variant.

    `emb` is [8, N, D] (variant 0 = the image itself). For image i and every other image j the
    score is max over variants t of cos(variant_t(i), j); the top-`k` j per i are kept, pairs are
    made unordered (best score of the two directions) and filtered at `min_sim`.
    Returns columns i, j, sim, transform (name of the best variant).
    """
    import torch

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    q = torch.from_numpy(emb).to(dev)
    gal = q[0]
    n = gal.shape[0]
    best: dict[tuple[int, int], tuple[float, int]] = {}
    for s in range(0, n, block):
        sims = torch.stack([q[t, s:s + block] @ gal.T for t in range(q.shape[0])])  # [8, b, N]
        top, which = sims.max(dim=0)
        top[torch.arange(top.shape[0]), torch.arange(s, s + top.shape[0])] = -2.0   # not itself
        vals, idx = top.topk(min(k, n - 1), dim=1)
        tr = which.gather(1, idx)
        for r in range(vals.shape[0]):
            i = s + r
            for v, j, t in zip(vals[r].tolist(), idx[r].tolist(), tr[r].tolist(), strict=True):
                if v < min_sim:
                    break
                key = (min(i, j), max(i, j))
                if key not in best or v > best[key][0]:
                    best[key] = (v, t)
    rows = [(i, j, v, TRANSFORMS[t]) for (i, j), (v, t) in best.items()]
    return pd.DataFrame(rows, columns=["i", "j", "sim", "transform"])


def annotate(pairs: pd.DataFrame, manifest: pd.DataFrame) -> pd.DataFrame:
    """Add path/species/source/group columns and the flags used by the review pages."""
    m = manifest.reset_index(drop=True)
    out = pd.DataFrame({
        "path_a": m["path"].to_numpy()[pairs["i"]], "path_b": m["path"].to_numpy()[pairs["j"]],
        "species_a": m["species"].to_numpy()[pairs["i"]],
        "species_b": m["species"].to_numpy()[pairs["j"]],
        "source_a": m["source"].to_numpy()[pairs["i"]],
        "source_b": m["source"].to_numpy()[pairs["j"]],
        "group_a": m["group"].to_numpy()[pairs["i"]], "group_b": m["group"].to_numpy()[pairs["j"]],
        "distance": pairs["sim"].to_numpy(), "transform": pairs["transform"].to_numpy(),
    })
    out["same_species"] = out["species_a"] == out["species_b"]
    out["same_group"] = out["group_a"] == out["group_b"]
    return out.sort_values("distance", ascending=False).reset_index(drop=True)


def species_linkages(emb: np.ndarray,
                     manifest: pd.DataFrame) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Average-linkage dendrogram per species on 1 - (best-variant cosine similarity).

    Returns {species: (row indices into the manifest, scipy linkage matrix)}. The similarity of
    two images is the maximum over the 8 flip/rotation variants (symmetrised), as in `find_pairs`.
    """
    import torch
    from scipy.cluster.hierarchy import linkage
    from scipy.spatial.distance import squareform

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = {}
    for sp, g in manifest.groupby("species"):
        idx = g.index.to_numpy()
        if len(idx) < 2:
            continue
        q = torch.from_numpy(emb[:, idx]).to(dev)
        sim = torch.stack([q[t] @ q[0].T for t in range(q.shape[0])]).max(dim=0).values
        sim = torch.maximum(sim, sim.T).cpu().numpy().astype(np.float64)
        dist = np.clip(1.0 - sim, 0.0, None)
        np.fill_diagonal(dist, 0.0)
        out[sp] = (idx, linkage(squareform(dist, checks=False), method="average"))
    return out


def average_links(linkages: dict, manifest: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Links (path_a, path_b) joining every member of an average-linkage cluster to its first
    member, for clusters cut at similarity `threshold`."""
    from scipy.cluster.hierarchy import fcluster

    paths = manifest["path"].to_numpy()
    rows = []
    for idx, z in linkages.values():
        lab = fcluster(z, t=1.0 - threshold, criterion="distance")
        order = pd.Series(np.arange(len(idx))).groupby(lab).apply(list)
        for members in order:
            for m in members[1:]:
                rows.append((paths[idx[members[0]]], paths[idx[m]]))
    return pd.DataFrame(rows, columns=["path_a", "path_b"])


# ---- effect of a threshold ----------------------------------------------------------------

def merged_group_stats(manifest: pd.DataFrame, links: pd.DataFrame) -> dict:
    """Merge groups along `links` (path_a, path_b) and report what it does to group sizes.

    `largest_group` is the biggest merged group (images), `largest_species` its main species,
    `largest_share` its share of that species' images, and `classes_over_10pct` the number of
    species that have a merged group holding more than 10 % of their images (such a group lands
    in one split and distorts that class's 70/15/15).
    """
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    g = dict(zip(manifest["path"], manifest["group"], strict=True))
    for a, b in zip(links["path_a"], links["path_b"], strict=True):
        ra, rb = find(g[a]), find(g[b])
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    new = manifest["group"].map(find)
    sizes = new.value_counts()
    changed = int((new != manifest["group"]).sum())
    top = sizes.index[0]
    top_species = manifest.loc[new == top, "species"].mode().iloc[0]
    per_species = manifest["species"].value_counts()
    big = pd.DataFrame({"species": manifest["species"], "group": new}).groupby(
        ["species", "group"]).size().groupby("species").max()
    return {"groups_merged": int(manifest["group"].nunique() - new.nunique()),
            "images_in_merged_groups": changed, "largest_group": int(sizes.iloc[0]),
            "largest_species": str(top_species),
            "largest_share": float(sizes.iloc[0] / per_species[top_species]),
            "classes_over_10pct": int((big / per_species[big.index] > 0.10).sum())}


# ---- reports ------------------------------------------------------------------------------

def _effect_rows(manifest: pd.DataFrame, links_by_t: dict[float, pd.DataFrame],
                 cross_by_t: dict[float, int]) -> str:
    rows = []
    for t, links in links_by_t.items():
        st = merged_group_stats(manifest, links)
        rows.append(
            f"<tr><td>&ge; {t:.3f}</td><td>{len(links)}</td>"
            f"<td>{st['images_in_merged_groups']}</td>"
            f"<td>{st['largest_group']} ({html.escape(st['largest_species'])}, "
            f"{100 * st['largest_share']:.0f}% of class)</td>"
            f"<td>{st['classes_over_10pct']}</td><td>{cross_by_t[t]}</td></tr>")
    return "".join(rows)


EFFECT_HEAD = """<table><tr><th>threshold</th><th>links</th><th>images in merged groups</th>
<th>largest group after merge</th><th>classes with a group &gt; 10% of the class</th>
<th>cross-species pairs to review</th></tr>"""


def threshold_page(pairs: pd.DataFrame, manifest: pd.DataFrame, root: Path, per_bin: int = 8,
                   seed: int = 0, avg_links: dict[float, pd.DataFrame] | None = None) -> str:
    """HTML page to choose the threshold: counts, merge effect and example pairs per bin."""
    new = pairs[~pairs["same_group"]]
    rng = random.Random(seed)
    stat_rows, sections = [], []
    for hi, lo in zip(BINS[:-1], BINS[1:], strict=True):
        inb = new[(new["distance"] >= lo) & (new["distance"] < hi)]
        same, cross = inb[inb["same_species"]], inb[~inb["same_species"]]
        stat_rows.append(f"<tr><td>{lo:.2f} - {min(hi, 1.0):.2f}</td><td>{len(same)}</td>"
                         f"<td>{len(cross)}</td></tr>")
        blocks = []
        for title, part in (("same species", same), ("different species", cross)):
            pick = part.iloc[sorted(rng.sample(range(len(part)), min(per_bin, len(part))))]
            cards = "".join(
                '<div class="pair">'
                + _card("A", r.path_a, r.species_a, r.source_a, root)
                + _card("B", r.path_b, r.species_b, r.source_b, root)
                + f'<p class="cap">sim {r.distance:.3f} via {html.escape(r.transform)}</p></div>'
                for r in pick.itertuples())
            blocks.append(f"<h4>{title} ({len(part)} pairs; {len(pick)} shown)</h4>"
                          f'<div class="row">{cards or "<i>none</i>"}</div>')
        sections.append(f'<section><h3>similarity {lo:.2f} to {min(hi, 1.0):.2f}</h3>'
                        + "".join(blocks) + "</section>")

    cross_by_t = {t: int((~new["same_species"] & (new["distance"] >= t)).sum())
                  for t in THRESHOLDS}
    single = {t: new[new["same_species"] & (new["distance"] >= t)][["path_a", "path_b"]]
              for t in THRESHOLDS}
    eff_single = _effect_rows(manifest, single, cross_by_t)
    eff_avg = _effect_rows(manifest, avg_links, cross_by_t) if avg_links else ""
    return f"""<!doctype html><html><head><meta charset="utf-8"><title>Near-copy threshold</title>
<style>body{{font-family:system-ui,sans-serif;margin:0;background:#f4f4f2;color:#222}}
h1,h2,p.lead{{margin:12px 20px}} section{{background:#fff;margin:12px 20px;padding:8px 14px}}
table{{border-collapse:collapse;margin:8px 20px;background:#fff}} td,th{{border:1px solid #ccc;
padding:3px 10px;text-align:right}} .row{{display:flex;flex-wrap:wrap;gap:14px}}
.pair{{display:flex;flex-wrap:wrap;gap:6px;max-width:760px;align-items:flex-start;
border:1px solid #ddd;padding:4px}} figure{{margin:0;max-width:240px}} img{{max-width:100%}}
figcaption{{font-size:12px}} .cap{{width:100%;margin:2px;font-size:12px}}</style></head><body>
<h1>Near-copy audit: DINOv2 ViT-S/14, best of 8 flip/rotation variants</h1>
<p class="lead">New pairs only (not already in one phash group). Pick the lowest similarity at
which the pairs still look like the same photo or leaf; below it they are just similar leaves.
Same-species pairs at or above the threshold are put into one group (one split). Different-species
pairs go to a review page for your keep/remove decision.</p>
<h2>Pairs per similarity bin</h2>
<table><tr><th>similarity</th><th>same species</th><th>different species</th></tr>
{''.join(stat_rows)}</table>
<h2>Effect of each threshold: single linkage (connected components, chains)</h2>
{EFFECT_HEAD}{eff_single}</table>
<h2>Effect of each threshold: average linkage per species (compact groups, no chains)</h2>
{EFFECT_HEAD}{eff_avg}</table>
<h2>Examples</h2>{''.join(sections)}</body></html>"""


# ---- commands -----------------------------------------------------------------------------

def run(a: argparse.Namespace) -> None:
    """Embed, find pairs and write the threshold page."""
    root = Path(a.root)
    manifest = pd.read_csv(a.manifest)
    emb_path = Path(a.embeddings)
    if emb_path.exists() and not a.recompute:
        emb = load_embeddings(emb_path, manifest["path"].tolist())
        print(f"loaded embeddings {emb.shape} from {emb_path}")
    else:
        print(f"embedding {len(manifest)} images with {MODEL} (8 variants each)")
        emb = embed(manifest["path"].tolist(), root, workers=a.workers)
        emb_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(emb_path, emb=emb.astype(np.float16),
                            paths=np.array(manifest["path"].tolist()))
    pairs = annotate(find_pairs(emb, k=a.k, min_sim=a.min_sim), manifest)
    out = Path(a.pairs_out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pairs.to_csv(out, index=False, lineterminator="\n")
    page = Path(a.page)
    page.parent.mkdir(parents=True, exist_ok=True)
    print("average-linkage clustering per species ...")
    lk = species_linkages(emb, manifest)
    avg = {t: average_links(lk, manifest, t) for t in THRESHOLDS}
    page.write_text(threshold_page(pairs, manifest, root, avg_links=avg), encoding="utf-8")
    new = pairs[~pairs["same_group"]]
    print(f"{len(pairs)} pairs >= {a.min_sim} ({len(new)} not already grouped; "
          f"{int(new['same_species'].sum())} same species) -> {out}\nthreshold page -> {page}")


def apply(a: argparse.Namespace) -> None:
    """Write the same-species links and the cross-species review page for threshold T."""
    manifest = pd.read_csv(a.manifest)
    pairs = pd.read_csv(a.pairs_out)
    new = pairs[(~pairs["same_group"]) & (pairs["distance"] >= a.threshold)]
    same, cross = new[new["same_species"]], new[~new["same_species"]]
    if a.linkage == "single":
        links = same[["path_a", "path_b", "distance"]].rename(columns={"distance": "sim"})
    else:
        lk = species_linkages(load_embeddings(a.embeddings, manifest["path"].tolist()), manifest)
        links = average_links(lk, manifest, a.threshold)
        links["sim"] = a.threshold
    Path(a.links_out).parent.mkdir(parents=True, exist_ok=True)
    links.to_csv(a.links_out, index=False, lineterminator="\n")
    sidecar = {"method": f"{a.linkage} linkage per species", "threshold": a.threshold,
               "embedding_model": MODEL, "views": TRANSFORMS, "similarity": "symmetric best view",
               "embeddings_sha256": hashlib.sha256(Path(a.embeddings).read_bytes()).hexdigest(),
               "links": len(links)}
    Path(str(a.links_out) + ".json").write_text(json.dumps(sidecar, indent=2), encoding="utf-8")
    st = merged_group_stats(manifest, links)

    seen = set()
    if Path(a.dups).exists():
        d = pd.read_csv(a.dups)
        d = d[d["cross_species"].astype(bool) & (d["distance"] <= 2)]
        seen = {frozenset(p) for p in zip(d["path_a"], d["path_b"], strict=True)}
    cross = cross[[frozenset(p) not in seen
                   for p in zip(cross["path_a"], cross["path_b"], strict=True)]]
    page = Path(a.cross_page)
    page.parent.mkdir(parents=True, exist_ok=True)
    page.write_text(render(cross.reset_index(drop=True), Path(a.root), a.threshold,
                           metric="cosine"), encoding="utf-8")
    print(f"threshold {a.threshold}: {len(links)} same-species links -> {a.links_out} "
          f"(merges {st['groups_merged']} groups, largest group {st['largest_group']} images = "
          f"{100 * st['largest_share']:.0f}% of {st['largest_species']}; "
          f"{st['classes_over_10pct']} classes have a group over 10% of the class)")
    print(f"{len(cross)} cross-species pairs to review -> {page}")


def main(argv: list[str] | None = None) -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("command", choices=["run", "apply"])
    ap.add_argument("--manifest", default="data/processed/manifest.csv")
    ap.add_argument("--root", default=".")
    ap.add_argument("--embeddings", default="data/processed/embeddings/dinov2_s14.npz")
    ap.add_argument("--pairs-out", default="data/processed/near_copy_pairs.csv")
    ap.add_argument("--page", default="data/processed/review/near_copy_threshold.html")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--min-sim", type=float, default=0.75)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--recompute", action="store_true")
    ap.add_argument("--threshold", type=float, help="similarity chosen by the researcher (apply)")
    ap.add_argument("--linkage", choices=["average", "single"], default="average",
                    help="how same-species pairs become groups (apply)")
    ap.add_argument("--links-out", default="ml/configs/near_copy_links.csv")
    ap.add_argument("--dups", default="data/processed/duplicates.csv")
    ap.add_argument("--cross-page", default="data/processed/review/near_copy_cross_pairs.html")
    a = ap.parse_args(argv)
    if a.command == "apply":
        if a.threshold is None:
            raise SystemExit("apply needs --threshold")
        apply(a)
    else:
        run(a)


if __name__ == "__main__":
    main()

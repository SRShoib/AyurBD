"""Dataset report from the manifest: counts, duplicate statistics, imbalance chart, samples.

Reads the outputs of ``build_manifest`` and writes to ``outputs.report_dir``:
``counts_by_species.csv``, ``counts_by_source.csv``, ``duplicates_summary.json``,
``class_imbalance.png``, ``duplicate_samples.jpg`` and ``report.md``.

Counts of *groups* (near-duplicate clusters) are the honest sample size: a species with
400 images in 100 groups has 100 independent images.

Usage:
    python -m ml.tools.dataset_report --config ml/configs/datasets.yaml [--min-groups 40]
"""
from __future__ import annotations

import argparse
import json
import logging
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from PIL import Image, ImageDraw, ImageFont, ImageOps  # noqa: E402

from ml.tools.build_manifest import load_config  # noqa: E402

log = logging.getLogger("dataset_report")

# Categorical slots 1-4 of the validated default palette (fixed order, one per source).
SOURCE_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"


Frames = tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]


def load_inputs(cfg: dict, base: Path) -> Frames:
    """Read manifest, duplicates, skipped and label map."""
    o = cfg["outputs"]
    read = lambda p: pd.read_csv(base / p, keep_default_na=False)  # noqa: E731
    manifest = read(o["manifest"])
    dups = read(o["duplicates"])
    if "merged" not in dups.columns:
        dups["merged"] = True
    for c in ("cross_source", "cross_species", "merged"):
        dups[c] = dups[c].astype(str).eq("True")
    skipped = read(o["skipped"])
    lm = pd.read_csv(base / cfg["label_map"], dtype=str, keep_default_na=False)
    return manifest, dups, skipped, lm


def source_order(cfg: dict) -> list[str]:
    """Dataset names in config order (fixes the colour of each source)."""
    return [d["name"] for d in cfg["datasets"]]


def md_table(df: pd.DataFrame) -> str:
    """Render a DataFrame as a GitHub markdown table (no extra dependency)."""
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "---|" * len(df.columns)
    body = ["| " + " | ".join(map(str, r)) + " |" for r in df.itertuples(index=False)]
    return "\n".join([head, sep, *body])


def counts_by_species(
    manifest: pd.DataFrame, lm: pd.DataFrame, sources: list[str], min_groups: int
) -> pd.DataFrame:
    """Images and groups per species, split by source, with a ``meets_min`` flag."""
    img = manifest.pivot_table(index="species", columns="source", values="path",
                               aggfunc="count", fill_value=0)
    grp = manifest.pivot_table(index="species", columns="source", values="group",
                               aggfunc="nunique", fill_value=0)
    out = pd.DataFrame(index=img.index)
    for s in sources:
        out[f"images_{s}"] = img.get(s, 0)
    out["images"] = img.sum(axis=1)
    out["groups"] = manifest.groupby("species").group.nunique()
    for s in sources:
        out[f"groups_{s}"] = grp.get(s, 0)
    out["n_sources"] = (img > 0).sum(axis=1)
    out["role"] = manifest.groupby("species").role.first()
    names = lm.drop_duplicates("scientific_name").set_index("scientific_name")
    for c in ("bangla_name_bn", "common_name"):
        if c in names.columns:
            out[c] = names[c].reindex(out.index).fillna("")
    out["meets_min"] = (out.role == "class") & (out.groups >= min_groups)
    out = out.sort_values(["images", "groups"], ascending=False, kind="stable")
    return out.reset_index()


def counts_by_source(
    manifest: pd.DataFrame, dups: pd.DataFrame, skipped: pd.DataFrame, datasets: list[dict]
) -> pd.DataFrame:
    """Images, species, groups, skipped files and duplicate pairs per source."""
    rows = []
    for ds in datasets:
        s, root = ds["name"], ds["root"].rstrip("/") + "/"
        m = manifest[manifest.source == s]
        rows.append({
            "source": s,
            "images": len(m),
            "expected": ds.get("expected_count", ""),
            "species": m.species.nunique(),
            "groups": m.group.nunique(),
            "skipped": int(skipped.path.str.startswith(root).sum()),
            "dup_pairs_within": int(((dups.source_a == s) & (dups.source_b == s)).sum()),
            "dup_pairs_cross": int(((dups.source_a == s) ^ (dups.source_b == s)).sum()),
        })
    return pd.DataFrame(rows)


def duplicate_summary(manifest: pd.DataFrame, dups: pd.DataFrame, top: int = 10) -> dict:
    """Pair counts, distance histogram, group-size histogram, largest and mixed groups."""
    sizes = manifest.groupby("group").size()
    by_group = manifest.groupby("group")
    largest = sizes.sort_values(ascending=False, kind="stable").head(top)
    mixed = [g for g, df in by_group if df.species.nunique() > 1]
    return {
        "images": len(manifest),
        "groups": int(sizes.size),
        "images_in_multi_image_groups": int(sizes[sizes > 1].sum()),
        "pairs_total": len(dups),
        "pairs_merged": int(dups.merged.sum()),
        "pairs_within_source": int((~dups.cross_source).sum()),
        "pairs_cross_source": int(dups.cross_source.sum()),
        "pairs_cross_species": int(dups.cross_species.sum()),
        "pairs_cross_species_not_merged": int((dups.cross_species & ~dups.merged).sum()),
        "pairs_by_distance": {
            int(k): int(v) for k, v in dups.distance.value_counts().sort_index().items()
        },
        "cross_species_pairs_by_distance": {
            int(k): int(v)
            for k, v in dups[dups.cross_species].distance.value_counts().sort_index().items()
        },
        "group_size_histogram": {
            int(k): int(v) for k, v in sizes.value_counts().sort_index().items()
        },
        "largest_groups": [
            {
                "group": g, "size": int(n),
                "species": sorted(by_group.get_group(g).species.unique().tolist()),
                "sources": sorted(by_group.get_group(g).source.unique().tolist()),
            }
            for g, n in largest.items()
        ],
        "mixed_species_groups": [
            {
                "group": g, "size": int(sizes[g]),
                "species": sorted(by_group.get_group(g).species.unique().tolist()),
                "sources": sorted(by_group.get_group(g).source.unique().tolist()),
            }
            for g in mixed
        ],
    }


def plot_imbalance(species: pd.DataFrame, sources: list[str], min_groups: int, out: Path) -> None:
    """Horizontal stacked bars: images per species, coloured by source, total labelled."""
    df = species.iloc[::-1]  # largest at the top
    height = max(4.0, 0.32 * len(df) + 1.6)
    fig, ax = plt.subplots(figsize=(10, height), dpi=150, layout="constrained")
    left = pd.Series(0, index=df.index, dtype=float)
    for s, color in zip(sources, SOURCE_COLORS, strict=False):
        vals = df[f"images_{s}"]
        ax.barh(range(len(df)), vals, left=left, height=0.62, color=color, label=s,
                edgecolor="white", linewidth=1.0)
        left += vals
    for y, (_, r) in enumerate(df.iterrows()):
        flag = "" if r.meets_min or r.role != "class" else "  (< min groups)"
        t = ax.annotate(f"{r.images}  ({r.groups} groups){flag}", (r.images, y),
                        xytext=(4, 0), textcoords="offset points", va="center",
                        fontsize=7.5, color=TEXT_2, annotation_clip=False)
        t.set_in_layout(False)
    labels = [
        f"{s}  [unknown_test]" if role != "class" else s
        for s, role in zip(df.species, df.role, strict=True)
    ]
    ax.set_yticks(range(len(df)), labels, fontsize=8, fontstyle="italic", color=TEXT)
    ax.set_xlabel("images (after removing unreadable files)", fontsize=9, color=TEXT_2)
    ax.set_title(f"Images per species by source dataset  (min {min_groups} groups per class)",
                 fontsize=10, color=TEXT, loc="left")
    ax.set_xlim(0, df.images.max() * 1.4)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(axis="x", colors=TEXT_2, labelsize=8)
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="lower right", fontsize=8, frameon=False, title="source", title_fontsize=8)
    fig.savefig(out)
    plt.close(fig)


def duplicate_montage(dups: pd.DataFrame, base: Path, out: Path, n: int = 16, seed: int = 0) -> int:
    """Side-by-side pairs: about half cross-species, a quarter merged cross-source, the rest
    merged within-source (random, seeded); shortfalls are filled from the other buckets."""
    if dups.empty:
        return 0
    rng = random.Random(seed)
    buckets = [
        (dups.cross_species, n // 2),
        (dups.cross_source & ~dups.cross_species, n // 4),
        (~dups.cross_source & ~dups.cross_species, n - n // 2 - n // 4),
    ]
    order, rest = [], []
    for mask, k in buckets:
        idx = dups.index[mask].tolist()
        rng.shuffle(idx)
        order += idx[:k]
        rest += idx[k:]
    order += rest[: max(0, n - len(order))]
    picks = dups.loc[order[:n]]
    tile, cap, gap = 220, 54, 8
    cols = 2  # pairs per row
    rows = (len(picks) + cols - 1) // cols
    W = cols * (2 * tile + 3 * gap)
    H = rows * (tile + cap + gap)
    sheet = Image.new("RGB", (W, H), "white")
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype("arial.ttf", 12)
    except OSError:
        font = ImageFont.load_default()
    for k, r in enumerate(picks.itertuples(index=False)):
        x0 = (k % cols) * (2 * tile + 3 * gap)
        y0 = (k // cols) * (tile + cap + gap)
        for side, p in enumerate((r.path_a, r.path_b)):
            with Image.open(base / p) as im:
                im.draft("RGB", (tile * 2, tile * 2))
                im = ImageOps.exif_transpose(im).convert("RGB")
                im = ImageOps.pad(im, (tile, tile), color="white")
            sheet.paste(im, (x0 + gap + side * (tile + gap), y0))
        kind = ("CROSS-SPECIES (not merged)" if r.cross_species and not r.merged
                else "CROSS-SPECIES" if r.cross_species
                else "cross-source" if r.cross_source else "within")
        text = (f"d={r.distance} {kind}\nA: {Path(r.path_a).parent.name}/{Path(r.path_a).name}"
                f"\nB: {Path(r.path_b).parent.name}/{Path(r.path_b).name}")
        draw.multiline_text((x0 + gap, y0 + tile + 2), text, fill=TEXT, font=font, spacing=1)
    sheet.save(out, quality=88)
    return len(picks)


def propose_classes(species: pd.DataFrame, min_groups: int) -> dict:
    """Class-list proposal: ``class`` species with >= ``min_groups`` groups; the rest listed."""
    def entry(r: pd.Series) -> dict:
        return {"species": r.species, "images": int(r.images), "groups": int(r.groups),
                "sources": int(r.n_sources)}

    cls = species[species.role == "class"]
    return {
        "min_groups": min_groups,
        "classes": [entry(r) for _, r in cls[cls.groups >= min_groups].iterrows()],
        "below_min": [entry(r) for _, r in cls[cls.groups < min_groups].iterrows()],
        "unknown_test": [entry(r) for _, r in species[species.role != "class"].iterrows()],
    }


def group_row(g: dict) -> str:
    """One markdown table row for a group entry of the duplicate summary."""
    species, sources = ", ".join(g["species"]), ", ".join(g["sources"])
    return f"| {g['size']} | {species} | {sources} | `{g['group']}` |"


def write_markdown(
    out: Path, species: pd.DataFrame, by_source: pd.DataFrame, summ: dict,
    skipped: pd.DataFrame, sources: list[str], min_groups: int,
) -> None:
    """Human-readable summary of everything above."""
    cls = species[species.role == "class"]
    lines = [
        "# Plant image dataset report",
        "",
        "Generated by `python -m ml.tools.dataset_report` from `data/processed/manifest.csv`.",
        "A *group* is a set of near-duplicate images (phash Hamming distance within the configured "
        "limit, merged transitively); groups never cross train/val/test.",
        "",
        "## Totals",
        "",
        f"- images in manifest: {summ['images']}",
        f"- groups: {summ['groups']}",
        f"- species: {species.species.nunique()} "
        f"({len(cls)} `class`, {len(species) - len(cls)} `unknown_test`)",
        f"- skipped files: {len(skipped)}",
        f"- near-duplicate pairs: {summ['pairs_total']} "
        f"({summ['pairs_within_source']} within a source, {summ['pairs_cross_source']} across "
        f"sources); merged into groups: {summ['pairs_merged']}",
        f"- pairs with different species labels: **{summ['pairs_cross_species']}** "
        f"({summ['pairs_cross_species_not_merged']} not merged; by distance: "
        f"{summ['cross_species_pairs_by_distance']}). These are similar-looking leaves or "
        "possible label errors; see `duplicate_samples.jpg` and `duplicates.csv`.",
        f"- images that share a group with another image: {summ['images_in_multi_image_groups']}",
        "",
        "## Per source",
        "",
        md_table(by_source),
        "",
        f"## Per species (sorted by images; `meets_min` = `class` with >= {min_groups} groups)",
        "",
        md_table(species[["species", "role", *[f"images_{s}" for s in sources], "images", "groups",
                 "n_sources", "meets_min"]]),
        "",
        "## Group sizes",
        "",
        "| group size | number of groups |",
        "|---|---|",
        *[f"| {k} | {v} |" for k, v in summ["group_size_histogram"].items()],
        "",
        "## Largest groups (check for chaining)",
        "",
        "| size | species | sources | group (smallest path) |",
        "|---|---|---|---|",
        *[group_row(g) for g in summ["largest_groups"]],
        "",
        f"## Groups with more than one species label ({len(summ['mixed_species_groups'])})",
        "",
        "Possible label errors or genuinely similar images; nothing is changed automatically.",
        "",
        "| size | species | sources | group |",
        "|---|---|---|---|",
        *[group_row(g) for g in summ["mixed_species_groups"]],
        "",
        "## Skipped files",
        "",
        "None." if skipped.empty else md_table(skipped),
        "",
        "Figures: `class_imbalance.png`, `duplicate_samples.jpg` (random pairs: about half "
        "cross-species (not merged), the rest merged same-species pairs).",
        "",
    ]
    out.write_text("\n".join(lines), encoding="utf-8")


def make_report(config_path: str | Path, base_dir: str | Path = ".", min_groups: int = 40) -> Path:
    """Write every report file; returns the report directory."""
    base = Path(base_dir).resolve()
    cfg = load_config(config_path)
    out_dir = base / cfg["outputs"]["report_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest, dups, skipped, lm = load_inputs(cfg, base)
    sources = source_order(cfg)

    species = counts_by_species(manifest, lm, sources, min_groups)
    by_source = counts_by_source(manifest, dups, skipped, cfg["datasets"])
    summ = duplicate_summary(manifest, dups)

    species.to_csv(out_dir / "counts_by_species.csv", index=False, encoding="utf-8")
    by_source.to_csv(out_dir / "counts_by_source.csv", index=False)
    (out_dir / "duplicates_summary.json").write_text(json.dumps(summ, indent=2), encoding="utf-8")
    (out_dir / "classes_proposed.yaml").write_text(
        yaml.safe_dump(propose_classes(species, min_groups), sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    plot_imbalance(species, sources, min_groups, out_dir / "class_imbalance.png")
    n = duplicate_montage(dups, base, out_dir / "duplicate_samples.jpg")
    write_markdown(out_dir / "report.md", species, by_source, summ, skipped, sources, min_groups)
    log.info("report written to %s (%d duplicate pairs shown)", out_dir, n)
    return out_dir


def main(argv: list[str] | None = None) -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", required=True, help="datasets.yaml")
    ap.add_argument("--base-dir", default=".", help="paths in the config are relative to this")
    ap.add_argument("--min-groups", type=int, default=40,
                    help="minimum groups (independent originals) for a species to be a class")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    make_report(a.config, a.base_dir, a.min_groups)


if __name__ == "__main__":
    main()

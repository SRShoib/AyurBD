"""Compare mask settings on two samples and build the review page.

Two samples are processed: the images of the rembg model comparison (`compare`: train images plus
its 3 unknown-class images, which are test-only and only viewed) and a random set of N train
images per class (`random`). u2net runs once per image (masks are cached). Three settings are
judged on that one mask:

- ``previous``: the setting before this round (not the original pipeline): connected-green
  repair, soft mask, 90 % green check, minimum coverage 5 %, "fragmented" rule on;
- ``two_rules``: the same mask with minimum coverage 1 % and no "fragmented" rule;
- ``combined``: the config file (u2net OR leaf-green, cleaned up, binary), same two rules plus
  the all-borders check.

Outputs: `rows.csv`, `summary.md` (fallbacks by reason, class and source) and `index.html`
(original | u2net only | combined mask).

    python -m ml.tools.mask_review --per-class-random 20
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import html
import io
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from ayurleaf.preprocess import (
    MaskFn,
    PreprocessConfig,
    build_mask,
    composite,
    green_check,
    judge_mask,
    limit_side,
    rembg_mask_fn,
)
from ml.tools.rembg_compare import sample_images

VARIANTS = ("previous", "two_rules", "combined")

EARLIER_RULE = {"green_hue_min": 70.0, "green_hue_max": 170.0, "green_min_val": 0.15,
                "repair_max_hole": 0.005, "hole_paper_delta": 0.0}
"""Colour rule and hole size before the wider rule of 2026-12-14."""

HARD_SPECIES = ["Moringa oleifera", "Centella asiatica", "Mentha spicata"]
EXTRA_PATHS = ["data/raw/BDMedicinalPlant/Test/Bohera/(1).jpg"]
"""Hard cases and the requested image of the model comparison (the `compare` sample)."""

BRANCH_SOURCE = "BDMedicinalPlant"
BRANCH_SPECIES = ["Ocimum tenuiflorum", "Terminalia chebula", "Cymbopogon citratus",
                  "Azadirachta indica"]
"""Branch photos where u2net loses leaves (tulsi, T. chebula, lemongrass, neem)."""


def variants(cfg: PreprocessConfig) -> dict[str, PreprocessConfig]:
    """The three settings compared; `combined` is the config file as it is. The other two keep
    the colour rule and hole size they had (`EARLIER_RULE`)."""
    two = replace(cfg, mask_mode="repair", binary_mask=False, max_border_share=1.0,
                  **EARLIER_RULE)
    previous = replace(two, min_coverage=0.05, min_largest_component=0.6)
    return {"previous": previous, "two_rules": two, "combined": cfg}


def build_sample(split: pd.DataFrame, manifest: pd.DataFrame, per_class_random: int,
                 seed: int, hard_species: list[str] | None = None,
                 extra_paths: list[str] | None = None) -> pd.DataFrame:
    """Union of the comparison sample and `per_class_random` random train images per class.

    Columns `in_compare` and `in_random` say which sample(s) each image belongs to.
    """
    compare = sample_images(split, 3, 3, 0, hard_species, 5, extra_paths, manifest)
    train = split[split["split"] == "train"]
    random = pd.concat([g.sample(min(per_class_random, len(g)), random_state=seed)
                        for _, g in train.groupby("species")])
    both = pd.concat([compare, random], ignore_index=True).drop_duplicates("path")
    out = both[["path", "species", "source"]].reset_index(drop=True)
    out["in_compare"] = out["path"].isin(set(compare["path"]))
    out["in_random"] = out["path"].isin(set(random["path"]))
    return out


def load_small(path: Path, cfg: PreprocessConfig) -> Image.Image:
    """The image as the mask network sees it (EXIF applied, longest side `max_side`)."""
    with Image.open(path) as im:
        return limit_side(ImageOps.exif_transpose(im).convert("RGB"), cfg.max_side)


def cached_mask(img: Image.Image, key: str, cache: Path, mask_fn: MaskFn) -> np.ndarray:
    """The network mask of `img`, stored as PNG under a hash of `key`."""
    file = cache / f"{hashlib.sha1(key.encode()).hexdigest()}.png"
    if file.exists():
        with Image.open(file) as im:
            alpha = np.asarray(im.convert("L"))
        if alpha.shape == (img.height, img.width):
            return alpha
    alpha = mask_fn(img)
    cache.mkdir(parents=True, exist_ok=True)
    Image.fromarray(alpha).save(file)
    return alpha


def apply_rules(img: Image.Image, alpha: np.ndarray, cfg: PreprocessConfig) -> dict:
    """Status, reason, kept share and coverage of one network mask under every setting.

    `u2net_kept` is the share of leaf-green pixels the network mask alone contains.
    """
    net = green_check(img, alpha, cfg)
    row = {"green_share": net["green_share"], "u2net_kept": net["green_kept"]}
    for name, c in variants(cfg).items():
        mask, extra = build_mask(img, alpha, c)
        info = judge_mask(img, mask, c)
        row.update({f"{name}_status": info["status"], f"{name}_reason": info["reason"],
                    f"{name}_kept": info["green_kept"], f"{name}_coverage": info["coverage"]})
    row.update({k: extra[k] for k in                                              # combined
                ("added_green_share", "filled_hole_share", "removed_share")})
    row.update({k: info[k] for k in ("border_share", "touches_all_sides")})
    return row


def _by(rows: pd.DataFrame, key: str) -> list[str]:
    """Markdown table of fallback counts per `key` (class or source) for every setting."""
    lines = [f"| {key} | images | " + " | ".join(VARIANTS) + " |",
             "|---|---|" + "---|" * len(VARIANTS)]
    groups = [*rows.groupby(key), ("**total**", rows)]
    for name, g in groups:
        counts = [str((g[f"{v}_status"] == "fallback").sum()) for v in VARIANTS]
        lines.append(f"| {name} | {len(g)} | " + " | ".join(counts) + " |")
    return lines


def summary_markdown(rows: pd.DataFrame, cfg: PreprocessConfig, seed: int = 1) -> str:
    """Fallbacks by reason, class and source for the two samples."""
    parts = {"compare sample": rows[rows["in_compare"]], "random sample": rows[rows["in_random"]]}
    lines = [
        "# Mask settings: fallback counts", "",
        f"Config hash `{cfg.sha256()}`, mask model {cfg.mask_model}, random-sample seed {seed}.",
        "",
        "These count which rules fire; a lower number does not show that the masks are better. "
        "Under `combined` the green check is true almost by construction (the mask contains the "
        "green pixels), so `green_lost` = 0 is not evidence of quality. `previous` is the setting "
        "before this round, not the original pipeline. The two samples overlap: do not add them.",
    ]
    for title, part in parts.items():
        lines += ["", f"## {title} ({len(part)} images)", "",
                  "| reason | " + " | ".join(VARIANTS) + " |", "|---|" + "---|" * len(VARIANTS)]
        for reason in ("coverage_low", "coverage_high", "all_borders", "fragmented",
                       "green_lost"):
            counts = [str((part[f"{v}_reason"] == reason).sum()) for v in VARIANTS]
            lines.append(f"| {reason} | " + " | ".join(counts) + " |")
        lines += ["", "### per source", "", *_by(part, "source")]
        lines += ["", "### per class", "", *_by(part, "species")]
        ok = part[part["combined_status"] == "ok"]
        lines += ["", "### combined mask, images that pass", "",
                  f"- colour mask added over 5 % of the image: "
                  f"{int((ok['added_green_share'] > 0.05).sum())}",
                  f"- colour mask added over 30 % of the image: "
                  f"{int((ok['added_green_share'] > 0.30).sum())}",
                  f"- foreground on over half of the border ring: "
                  f"{int((ok['border_share'] > 0.5).sum())}",
                  f"- touching all four sides (not a failure rule): "
                  f"{int(ok['touches_all_sides'].sum())}",
                  "", "### all images of the sample", "",
                  f"- green check not applicable (under {cfg.green_min_share:.0%} green): "
                  f"{int((part['green_share'] < cfg.green_min_share).sum())}"]
    return "\n".join(lines) + "\n"


def branch_examples(rows: pd.DataFrame, n: int = 5) -> pd.DataFrame:
    """Branch photos of `BRANCH_SPECIES` where u2net alone keeps least: one per species, then the
    next worst until there are `n`."""
    pool = rows[(rows["source"] == BRANCH_SOURCE)
                & rows["species"].isin(BRANCH_SPECIES)].sort_values("u2net_kept", kind="stable")
    first = pool.drop_duplicates("species")
    rest = pool.drop(first.index).head(max(0, n - len(first)))
    return pd.concat([first, rest]).head(n)


def review_sections(rows: pd.DataFrame, cfg: PreprocessConfig,
                    n: int = 30) -> dict[str, pd.DataFrame]:
    """The rows shown on the review page, one frame per section."""
    ok = rows[rows["combined_status"] == "ok"]
    applies = ok[ok["green_share"] >= cfg.green_min_share]
    fallback = rows[rows["combined_status"] == "fallback"]
    return {
        f"{n} images that PASS where u2net alone kept the least green":
            applies.nsmallest(n, "u2net_kept"),
        "5 BDMedicinalPlant branch photos (tulsi, T. chebula, lemongrass, neem)":
            branch_examples(rows),
        "Extra: 20 passing images where the colour mask added most (check for background)":
            ok.nlargest(20, "added_green_share"),
        f"Extra: images that fall back with the combined mask (up to {n})": fallback.head(n),
    }


def _tag(img: Image.Image, side: int = 448) -> str:
    im = img.copy()
    im.thumbnail((side, side))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=88)
    data = base64.b64encode(buf.getvalue()).decode("ascii")
    return f'<img loading="lazy" src="data:image/jpeg;base64,{data}">'


def render(sections: dict[str, pd.DataFrame], cfg: PreprocessConfig, root: Path,
           cache: Path, mask_fn: MaskFn) -> str:
    """Review page: original | u2net only | combined mask (both binary). Masks are drawn even
    when the image would fall back."""
    net_only = replace(cfg, mask_mode="u2net", binary_mask=True)
    body = []
    for title, frame in sections.items():
        table = [f"<h3>{html.escape(title)} ({len(frame)})</h3><table><tr><th>original</th>"
                 "<th>u2net only</th><th>combined mask</th></tr>"]
        for r in frame.itertuples():
            img = load_small(root / r.path, cfg)
            alpha = cached_mask(img, r.path, cache, mask_fn)
            net, _ = build_mask(img, alpha, net_only)
            both, _ = build_mask(img, alpha, cfg)
            failed = r.combined_status == "fallback"
            flag = ' class="fail"' if failed else ""
            verdict = (f"fallback ({r.combined_reason}): unmasked image used" if failed
                       else "passes: used masked")
            table.append(
                f"<tr><td>{_tag(img)}<b>{html.escape(r.species)}</b><small>"
                f"{html.escape(r.source)}, {html.escape(Path(r.path).name)}</small></td>"
                f"<td>{_tag(composite(img, net, cfg.fill))}<small>green kept "
                f"{r.u2net_kept:.0%}</small></td>"
                f"<td{flag}>{_tag(composite(img, both, cfg.fill))}<small>green kept "
                f"{r.combined_kept:.0%}, colour mask added {r.added_green_share:.0%} of the image"
                f"<br>{verdict}</small></td></tr>")
        body.append("".join(table) + "</table>")
    return f"""<!doctype html><html><head><meta charset="utf-8">
<title>Mask review</title>
<style>body{{font-family:system-ui,sans-serif;margin:16px;background:#f4f4f2}}
table{{border-collapse:collapse}} td,th{{border:2px solid #ccc;padding:4px;vertical-align:top;
background:#fff;text-align:center}} img{{width:360px;display:block;margin:auto;cursor:zoom-in}}
img.big{{width:720px;cursor:zoom-out}} td.fail{{border-color:#d03b3b;background:#fde8e4}}
small{{color:#555;display:block}}</style></head><body>
<h2>Mask review: u2net only against the combined mask</h2>
<p>Train images (the branch and lowest sections may include the 3 unknown-class images of the
comparison sample). Both mask columns are binary. "Green kept" = share of the leaf-green pixels
inside the mask; in the combined column it is close to 100 % by construction, so look at the
picture: missing yellow or brown leaf parts, and background that was taken as leaf. Click an
image to enlarge it.</p>
{''.join(body)}
<script>document.addEventListener('click',e=>{{if(e.target.tagName==='IMG')
e.target.classList.toggle('big')}})</script></body></html>"""


def main(argv: list[str] | None = None) -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--split", default="data/processed/split.csv")
    ap.add_argument("--manifest", default="data/processed/manifest.csv")
    ap.add_argument("--config", default="ml/configs/preprocess.yaml")
    ap.add_argument("--per-class-random", type=int, default=20)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--root", default=".")
    ap.add_argument("--out-dir", default="data/processed/report/mask_repair")
    a = ap.parse_args(argv)

    cfg = PreprocessConfig.from_yaml(a.config)
    root, out = Path(a.root), Path(a.out_dir)
    cache = out / "masks" / cfg.mask_model
    sample = build_sample(pd.read_csv(a.split), pd.read_csv(a.manifest), a.per_class_random,
                          a.seed, HARD_SPECIES, EXTRA_PATHS)
    mask_fn = rembg_mask_fn(cfg.mask_model)
    rows = []
    for i, r in enumerate(sample.itertuples(), 1):
        img = load_small(root / r.path, cfg)
        rows.append(apply_rules(img, cached_mask(img, r.path, cache, mask_fn), cfg))
        if i % 100 == 0:
            print(f"{i}/{len(sample)}", flush=True)
    table = pd.concat([sample, pd.DataFrame(rows)], axis=1)
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "rows.csv", index=False)
    (out / "summary.md").write_text(summary_markdown(table, cfg, a.seed), encoding="utf-8")
    (out / "index.html").write_text(
        render(review_sections(table, cfg), cfg, root, cache, mask_fn), encoding="utf-8")
    print(f"{len(table)} images -> {out}")


if __name__ == "__main__":
    main()

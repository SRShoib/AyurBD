"""Check page for the leaf-colour rule on risky backgrounds (coloured paper).

For each case (species, background colour) the train images whose paper is most strongly of that
colour are picked from the split, so the page shows the hardest photos for a colour mask, not
random ones. Columns: original | combined mask with every small hole filled | the mask as the
config builds it (holes of the paper's colour left open, `hole_paper_delta`).

    python -m ml.tools.background_check --per-case 3
"""
from __future__ import annotations

import argparse
import html
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from ayurleaf.preprocess import (
    PreprocessConfig,
    build_mask,
    composite,
    judge_mask,
    rembg_mask_fn,
)
from ml.tools.mask_review import _tag, cached_mask, load_small

CASES: list[tuple[str | None, str, float, float]] = [
    ("Cymbopogon citratus", "blue paper", 180.0, 260.0),
    ("Euphorbia tithymaloides", "warmest paper in these photos (close to neutral)", 0.0, 75.0),
    (None, "cream / yellow paper, any species", 25.0, 75.0),
    ("Ocimum tenuiflorum", "purple / pink paper", 255.0, 360.0),
    ("Azadirachta indica", "purple / pink paper", 255.0, 360.0),
]
"""(species or None for all train images, paper colour, hue from, hue to) in degrees. A named
species is taken from BDMedicinalPlant only."""


def background_colour(img: Image.Image, frame: float = 0.08) -> tuple[float, float]:
    """Hue (degrees) and saturation of the paper-like pixels in the outer frame of a photo.

    Medians over the pixels of the frame with HSV value above 0.45 and saturation below 0.35
    (paper, not leaf shadow and not a leaf that reaches the frame);
    the hue median is taken around the circular mean so that red/pink does not wrap. Returns
    ``(nan, nan)`` if the frame has no such pixel.
    """
    small = img.convert("RGB")
    small.thumbnail((160, 160))
    hsv = np.asarray(small.convert("HSV"), dtype=np.float64)
    h, w = hsv.shape[:2]
    m = max(1, round(frame * min(h, w)))
    edge = np.ones((h, w), dtype=bool)
    edge[m:-m, m:-m] = False
    pick = hsv[edge & (hsv[..., 2] > 0.45 * 255) & (hsv[..., 1] < 0.35 * 255)]
    if not len(pick):
        return float("nan"), float("nan")
    angle = pick[:, 0] * 2 * np.pi / 255.0
    centre = np.arctan2(np.sin(angle).mean(), np.cos(angle).mean())
    offset = np.median(np.angle(np.exp(1j * (angle - centre))))
    return (float(np.degrees(centre + offset) % 360.0), float(np.median(pick[:, 1]) / 255.0))


def _colour_of(path: Path) -> tuple[float, float]:
    with Image.open(path) as im:
        im.draft("RGB", (320, 320))
        return background_colour(im)


def pick_cases(split: pd.DataFrame, per_case: int, root: Path) -> pd.DataFrame:
    """The `per_case` train images per case with the most saturated paper of that hue, one per
    near-duplicate group. Columns `case`, `bg_hue`, `bg_sat`, `matching`, `of`."""
    train = split[split["split"] == "train"]
    wanted = [train if species is None else
              train[(train["species"] == species) & (train["source"] == "BDMedicinalPlant")]
              for species, *_ in CASES]
    paths = sorted(set().union(*(set(rows["path"]) for rows in wanted)))
    with ThreadPoolExecutor(max_workers=8) as pool:
        colour = dict(zip(paths, pool.map(lambda p: _colour_of(root / p), paths), strict=True))
    out = []
    for (species, paper, lo, hi), rows in zip(CASES, wanted, strict=True):
        rows = rows.copy()
        rows["bg_hue"] = [colour[p][0] for p in rows["path"]]
        rows["bg_sat"] = [colour[p][1] for p in rows["path"]]
        hit = rows[(rows["bg_hue"] >= lo) & (rows["bg_hue"] < hi)]
        best = hit.sort_values("bg_sat", ascending=False).drop_duplicates("group").head(per_case)
        out.append(best.assign(case=f"{species or 'Any species'}: {paper}", matching=len(hit),
                               of=len(rows)))
    return pd.concat(out, ignore_index=True)


def render(rows: list[dict]) -> str:
    """The page: original | every small hole filled | config mask, grouped by case."""
    body, case = [], None
    for r in rows:
        if r["case"] != case:
            case = r["case"]
            body.append(f"<tr><th colspan=3>{html.escape(case)} ({r['matching']} of {r['of']} "
                        "train images searched have this paper hue)</th></tr>")
        body.append(f"<tr><td>{r['orig']}<small>{html.escape(r['name'])}: paper hue "
                    f"{r['bg_hue']:.0f}, saturation {r['bg_sat']:.2f}</small></td>"
                    f"<td>{r['masked']}<small>{html.escape(r['note'])}</small></td>"
                    f"<td>{r['open']}<small>{html.escape(r['open_note'])}</small></td></tr>")
    return f"""<!doctype html><html><head><meta charset="utf-8">
<title>Background check</title>
<style>body{{font-family:system-ui,sans-serif;margin:16px;background:#f4f4f2}}
table{{border-collapse:collapse}} td,th{{border:2px solid #ccc;padding:4px;vertical-align:top;
background:#fff;text-align:center}} img{{width:380px;display:block;margin:auto;cursor:zoom-in}}
img.big{{width:840px;cursor:zoom-out}} small{{color:#555;display:block}}</style></head><body>
<h2>Leaf-colour rule on coloured paper: the most strongly coloured train photos</h2>
<table><tr><th>original</th><th>every small hole filled</th>
<th>config: paper-coloured holes left open</th></tr>{''.join(body)}</table>
<script>document.addEventListener('click',e=>{{if(e.target.tagName==='IMG')
e.target.classList.toggle('big')}})</script></body></html>"""


def main(argv: list[str] | None = None) -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--split", default="data/processed/split.csv")
    ap.add_argument("--config", default="ml/configs/preprocess.yaml")
    ap.add_argument("--per-case", type=int, default=3)
    ap.add_argument("--root", default=".")
    ap.add_argument("--out", default="data/processed/report/mask_repair/background_check.html")
    a = ap.parse_args(argv)

    cfg = PreprocessConfig.from_yaml(a.config)
    root, out = Path(a.root), Path(a.out)
    picked = pick_cases(pd.read_csv(a.split), a.per_case, root)
    mask_fn = rembg_mask_fn(cfg.mask_model)
    rows = []
    for r in picked.itertuples():
        img = load_small(root / r.path, cfg)
        alpha = cached_mask(img, r.path, out.parent / "masks" / cfg.mask_model, mask_fn)
        mask, extra = build_mask(img, alpha, replace(cfg, hole_paper_delta=0.0))
        gaps, gap_extra = build_mask(img, alpha, cfg)
        info = judge_mask(img, gaps, cfg)
        note = (f"{info['status']} {info['reason']}: foreground {info['coverage']:.0%}, "
                f"{info['border_share']:.0%} of the edge, holes filled "
                f"{extra['filled_hole_share']:.1%} of the image")
        rows.append({"case": r.case, "matching": r.matching, "of": r.of, "bg_hue": r.bg_hue,
                     "bg_sat": r.bg_sat, "name": Path(r.path).name, "orig": _tag(img, 640),
                     "masked": _tag(composite(img, mask, cfg.fill), 640), "note": note,
                     "open": _tag(composite(img, gaps, cfg.fill), 640),
                     "open_note": f"holes filled {gap_extra['filled_hole_share']:.1%} of the "
                                  "image"})
        print(f"{r.case:45s} {Path(r.path).name:14s} hue {r.bg_hue:4.0f} sat {r.bg_sat:.2f} "
              f"| {note}")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render(rows), encoding="utf-8")
    print(f"{len(rows)} images -> {out}")


if __name__ == "__main__":
    main()

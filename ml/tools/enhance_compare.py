"""Compare enhancement settings by eye before the full preprocessing run.

One row per train image: original | strong enhancement | mild enhancement | no enhancement. All
three processed columns share one background mask (u2net) and the same pipeline
(`ayurleaf.preprocess.preprocess_image`), so they differ only in the enhancement step. Fallback
images (mask rejected) are shown with a red border: there the enhancement acts on the whole photo.

The page also prints what each setting does to the leaf pixels (lightness, contrast, saturation),
averaged over the sample. The researcher chooses by eye; nothing is written to the config here.

    python -m ml.tools.enhance_compare --per-class 3
"""
from __future__ import annotations

import argparse
import base64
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
    enhance,
    limit_side,
    preprocess_image,
    rembg_mask_fn,
)
from ml.tools.rembg_compare import sample_images

MILD_OPENCV_CLIP = 1.5
"""Mild clip limit, as OpenCV's `clipLimit` (multiple of the uniform histogram bin height)."""


def variants(cfg: PreprocessConfig) -> dict[str, PreprocessConfig]:
    """The three settings on the page; `strong` is the setting used before 2026-12-14."""
    return {"strong": replace(cfg, clahe_method="skimage", clahe_clip=0.02),
            "mild": replace(cfg, clahe_method="opencv", clahe_clip=MILD_OPENCV_CLIP),
            "none": replace(cfg, clahe_clip=0.0)}


def colour_change(before: Image.Image, after: Image.Image, leaf: np.ndarray) -> dict:
    """Change of lightness (mean), contrast (std ratio) and HSV saturation (ratio) on `leaf`."""
    from skimage import color

    def stats(img: Image.Image) -> tuple[float, float, float]:
        arr = np.asarray(img.convert("RGB"), dtype=np.float64) / 255.0
        light = color.rgb2lab(arr)[..., 0][leaf]
        sat = np.asarray(img.convert("RGB").convert("HSV"))[..., 1][leaf] / 255.0
        return float(light.mean()), float(light.std()), float(sat.mean())

    l0, c0, s0 = stats(before)
    l1, c1, s1 = stats(after)
    return {"lightness": l1 - l0, "contrast": c1 / max(c0, 1e-6),
            "saturation": s1 / max(s0, 1e-6)}


def process(orig: Image.Image, mask_fn: MaskFn, cfg: PreprocessConfig) -> dict:
    """All variants of one image with a single shared mask."""
    small = limit_side(orig, cfg.max_side)
    alpha = mask_fn(small)
    out = {}
    for name, c in variants(cfg).items():
        img, info = preprocess_image(orig, lambda _: alpha, c)
        leaf = alpha > c.alpha_threshold
        if info["status"] != "ok" or not leaf.any():
            leaf = np.ones_like(leaf)
        out[name] = {"img": img, "info": info,
                     "change": colour_change(small, enhance(small, c), leaf)}
    return out


def _tag(img: Image.Image, side: int) -> str:
    im = img.copy()
    im.thumbnail((side, side))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=90)
    data = base64.b64encode(buf.getvalue()).decode("ascii")
    return f'<img loading="lazy" src="data:image/jpeg;base64,{data}">'


def render(rows: list[dict], cfg: PreprocessConfig) -> str:
    """The comparison page. Click an image to see it at full size."""
    heads = []
    for name, c in variants(cfg).items():
        mean = {k: float(np.mean([r["variants"][name]["change"][k] for r in rows]))
                for k in ("lightness", "contrast", "saturation")}
        if c.clahe_clip <= 0:
            setting = "no enhancement"
        elif c.clahe_method == "opencv":
            setting = f"CLAHE on L, clip limit {c.clahe_clip:g} (OpenCV scale)"
        else:
            setting = (f"scikit-image CLAHE on L, clip {c.clahe_clip:g} (about "
                       f"{c.clahe_clip * 256:.1f} on OpenCV's scale) plus full-range stretch")
        heads.append(
            f"<th>{name}<br><small>{setting}<br>leaf pixels: lightness {mean['lightness']:+.1f} "
            f"of 100, contrast x{mean['contrast']:.2f}, saturation x{mean['saturation']:.2f}"
            "</small></th>")
    body = []
    for r in rows:
        info = r["variants"]["strong"]["info"]
        flag = ' class="fail"' if info["status"] == "fallback" else ""
        status = info["status"] + (f" ({info['reason']})" if info["reason"] else "")
        cells = [f"<td>{_tag(r['orig'], cfg.size)}<b>{html.escape(r['species'])}</b><br>"
                 f"<small>{html.escape(r['source'])}, {html.escape(Path(r['path']).name)}<br>"
                 f"{html.escape(status)}</small></td>"]
        cells += [f"<td{flag}>{_tag(v['img'], cfg.size)}</td>" for v in r["variants"].values()]
        body.append("<tr>" + "".join(cells) + "</tr>")
    n_fail = sum(r["variants"]["strong"]["info"]["status"] == "fallback" for r in rows)
    return f"""<!doctype html><html><head><meta charset="utf-8">
<title>Enhancement comparison</title>
<style>body{{font-family:system-ui,sans-serif;margin:16px;background:#f4f4f2}}
table{{border-collapse:collapse}} td,th{{border:1px solid #ccc;padding:4px;vertical-align:top;
background:#fff;text-align:center}} img{{width:320px;display:block;margin:auto;cursor:zoom-in}}
img.big{{width:512px;cursor:zoom-out}} td.fail{{background:#e8735a}} th{{position:sticky;top:0}}
small{{color:#555}}</style></head><body>
<h2>Enhancement comparison (same u2net mask in every column)</h2>
<p>{len(rows)} train images; {n_fail} fell back to the unmasked photo (red frame). Click an image
to see it at full 512 px.</p>
<table><tr><th>original</th>{''.join(heads)}</tr>{''.join(body)}</table>
<script>document.addEventListener('click',e=>{{if(e.target.tagName==='IMG')
e.target.classList.toggle('big')}})</script></body></html>"""


def run(sample: pd.DataFrame, mask_fn: MaskFn, cfg: PreprocessConfig, root: Path) -> list[dict]:
    """Process every sampled image."""
    rows = []
    for r in sample.itertuples():
        with Image.open(root / r.path) as im:
            orig = ImageOps.exif_transpose(im).convert("RGB")
        rows.append({"path": r.path, "species": r.species, "source": r.source, "orig": orig,
                     "variants": process(orig, mask_fn, cfg)})
    return rows


def main(argv: list[str] | None = None) -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--split", default="data/processed/split.csv")
    ap.add_argument("--config", default="ml/configs/preprocess.yaml")
    ap.add_argument("--model", default="u2net")
    ap.add_argument("--per-class", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--root", default=".")
    ap.add_argument("--out", default="data/processed/report/enhance_compare/index.html")
    a = ap.parse_args(argv)

    # train images only (no unknown class, which is test-only)
    sample = sample_images(pd.read_csv(a.split), a.per_class, 0, a.seed)
    cfg = PreprocessConfig.from_yaml(a.config)
    rows = run(sample, rembg_mask_fn(a.model), cfg, Path(a.root))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render(rows, cfg), encoding="utf-8")
    for name in variants(cfg):
        mean = {k: np.mean([r["variants"][name]["change"][k] for r in rows])
                for k in ("lightness", "contrast", "saturation")}
        print(f"{name:>8}: lightness {mean['lightness']:+.1f}, contrast x{mean['contrast']:.2f}, "
              f"saturation x{mean['saturation']:.2f}")
    print(f"{len(rows)} images -> {out}")


if __name__ == "__main__":
    main()

"""Compare rembg models on a small sample before the full preprocessing run.

Samples N train-split images per class (seeded, spread across source datasets) plus a few
unknown-class images, extra "hard case" images of chosen species (train split) and any images
the researcher asks for by path, runs every model through the real `preprocess_image` pipeline
and writes one HTML page: original | model A result | model B result, with the foreground
coverage, the failure status and seconds per image. The researcher picks the model by eye;
nothing else is preprocessed before that. Sampled images are train images only; explicitly
requested paths are shown whatever their split (the choice is visual and uses no labels).

    python -m ml.tools.rembg_compare --per-class 3 --models u2net isnet-general-use \
        --hard-species "Moringa oleifera" "Centella asiatica" "Mentha spicata" \
        --extra-paths "data/raw/BDMedicinalPlant/Test/Bohera/(1).jpg"
"""
from __future__ import annotations

import argparse
import base64
import html
import io
import time
from pathlib import Path

import pandas as pd
from PIL import Image, ImageOps

from ayurleaf.preprocess import PreprocessConfig, preprocess_image, rembg_mask_fn

THUMB = 300


def sample_images(split: pd.DataFrame, per_class: int, n_unknown: int, seed: int,
                  hard_species: list[str] | None = None, hard_per_species: int = 5,
                  extra_paths: list[str] | None = None,
                  lookup: pd.DataFrame | None = None) -> pd.DataFrame:
    """The comparison sample, with a `set` column: `class`, `unknown`, `hard`, `requested`.

    `per_class` train images per species, round-robin over source datasets (seeded); `n_unknown`
    unknown-class images; `hard_per_species` further train images (not already sampled) for each
    species in `hard_species`; and every path in `extra_paths` (looked up in `lookup`, the
    manifest, or in `split`). Only train and unknown images are ever sampled.
    """
    parts = []
    train = split[split["split"] == "train"]
    for _, g in train.groupby("species"):
        parts.append(_spread(g, per_class, seed).assign(set="class"))
    unk = split[split["split"] == "unknown"]
    if n_unknown and len(unk):
        parts.append(_spread(unk, n_unknown, seed).assign(set="unknown"))
    taken = {p for part in parts for p in part["path"]}
    for sp in hard_species or []:
        g = train[(train["species"] == sp) & ~train["path"].isin(taken)]
        if g.empty:
            raise ValueError(f"no train images left for hard-case species {sp!r}")
        part = _spread(g, hard_per_species, seed + 1).assign(set="hard")
        taken |= set(part["path"])
        parts.append(part)
    if extra_paths:
        src = lookup if lookup is not None else split
        found = src[src["path"].isin(extra_paths)]
        missing = set(extra_paths) - set(found["path"])
        if missing:
            raise ValueError(f"requested paths not in the manifest/split: {sorted(missing)}")
        parts.append(found.drop_duplicates("path").assign(set="requested"))
    out = pd.concat(parts, ignore_index=True)
    order = {"requested": 0, "hard": 1, "class": 2, "unknown": 3}
    return out.sort_values("set", key=lambda c: c.map(order), kind="stable").reset_index(drop=True)


def _spread(g: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Pick `n` rows, cycling through the sources so they are as varied as possible."""
    g = g.sample(frac=1.0, random_state=seed)
    by_src = {s: list(d.index) for s, d in g.groupby("source", sort=True)}
    picked: list[int] = []
    while len(picked) < min(n, len(g)):
        for s in list(by_src):
            if by_src[s] and len(picked) < n:
                picked.append(by_src[s].pop(0))
    return g.loc[picked]


def _b64(img: Image.Image) -> str:
    im = img.copy()
    im.thumbnail((THUMB, THUMB))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=82)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def run(sample: pd.DataFrame, models: list[str], cfg: PreprocessConfig,
        root: Path) -> tuple[list[dict], dict[str, dict]]:
    """Process every sampled image with every model; returns per-image rows and per-model stats."""
    fns = {m: rembg_mask_fn(m) for m in models}
    rows, times = [], {m: [] for m in models}
    for r in sample.itertuples():
        with Image.open(root / r.path) as im:
            orig = ImageOps.exif_transpose(im).convert("RGB")
        row = {"path": r.path, "species": r.species, "source": r.source, "set": r.set,
               "orig": _b64(orig), "models": {}}
        for m in models:
            t = time.perf_counter()
            out, info = preprocess_image(orig, fns[m], cfg)
            dt = time.perf_counter() - t
            times[m].append(dt)
            row["models"][m] = {"img": _b64(out), "seconds": dt, **info}
        rows.append(row)
    stats = {}
    for m in models:
        infos = [r["models"][m] for r in rows]
        stats[m] = {"mean_seconds": sum(times[m]) / len(times[m]),
                    "fallbacks": sum(i["status"] == "fallback" for i in infos),
                    "green_lost": sum(i["reason"] == "green_lost" for i in infos),
                    "n": len(infos)}
    return rows, stats


def render(rows: list[dict], stats: dict[str, dict], models: list[str], n_total: int,
           n_classes: int = 30) -> str:
    """HTML page: one row per image, one column per model."""
    head = "".join(
        f"<th>{html.escape(m)}<br><small>{s['fallbacks']}/{s['n']} fallbacks "
        f"({s['green_lost']} by the green check), "
        f"{s['mean_seconds']:.2f} s/image (CPU) &rarr; about "
        f"{s['mean_seconds'] * n_total / 3600:.1f} h for {n_total} images on one process"
        f"</small></th>" for m, s in stats.items())
    body = []
    for r in rows:
        cells = [f'<td><img src="data:image/jpeg;base64,{r["orig"]}"><br>'
                 f"<b>{html.escape(r['species'])}</b><br><small>{html.escape(r['source'])}, "
                 f"{html.escape(r['set'])}<br>{html.escape(Path(r['path']).name)}</small></td>"]
        for m in models:
            d = r["models"][m]
            flag = ' class="fail"' if d["status"] == "fallback" else ""
            cells.append(
                f'<td{flag}><img src="data:image/jpeg;base64,{d["img"]}"><br>'
                f"<small>coverage {d['coverage']:.2f}, largest blob {d['largest_component']:.2f}, "
                f"green {d['green_share']:.2f} / kept {d['green_kept']:.2f}, "
                f"{d['status']}{(' (' + d['reason'] + ')') if d['reason'] else ''}</small></td>")
        body.append("<tr>" + "".join(cells) + "</tr>")
    return f"""<!doctype html><html><head><meta charset="utf-8"><title>rembg comparison</title>
<style>body{{font-family:system-ui,sans-serif;margin:16px;background:#f4f4f2}}
table{{border-collapse:collapse}} td,th{{border:1px solid #ccc;padding:4px;vertical-align:top;
background:#fff;text-align:center}} img{{max-width:{THUMB}px;display:block;margin:auto}}
td.fail{{background:#fde8e4}} small{{color:#555}}</style></head><body>
<h2>Background removal: model comparison</h2>
<p>{len(rows)} images: requested cases first, then hard cases, then {n_classes} classes, then
unknown class. Sampled images are train images. Pipeline = mask, CLAHE enhancement,
leaf on constant fill, letterbox 512. Red cells fell back to the unmasked enhanced image.</p>
<table><tr><th>Original</th>{head}</tr>{''.join(body)}</table></body></html>"""


def main(argv: list[str] | None = None) -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--split", default="data/processed/split.csv")
    ap.add_argument("--config", default="ml/configs/preprocess.yaml")
    ap.add_argument("--models", nargs="+", default=["u2net", "isnet-general-use"])
    ap.add_argument("--per-class", type=int, default=3)
    ap.add_argument("--unknown", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--manifest", default="data/processed/manifest.csv",
                    help="used to look up --extra-paths")
    ap.add_argument("--hard-species", nargs="*", default=[])
    ap.add_argument("--hard-per-species", type=int, default=5)
    ap.add_argument("--extra-paths", nargs="*", default=[],
                    help="images always shown (e.g. a known failure case)")
    ap.add_argument("--root", default=".")
    ap.add_argument("--out", default="data/processed/report/rembg_model_compare/index.html")
    a = ap.parse_args(argv)

    split = pd.read_csv(a.split)
    sample = sample_images(split, a.per_class, a.unknown, a.seed, a.hard_species,
                           a.hard_per_species, a.extra_paths, pd.read_csv(a.manifest))
    cfg = PreprocessConfig.from_yaml(a.config)
    rows, stats = run(sample, a.models, cfg, Path(a.root))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render(rows, stats, a.models, len(pd.read_csv(a.split))), encoding="utf-8")
    for m, s in stats.items():
        print(f"{m}: {s['fallbacks']}/{s['n']} fallbacks ({s['green_lost']} by the green check), "
              f"{s['mean_seconds']:.2f} s/image")
    print(f"{len(rows)} images -> {out}")


if __name__ == "__main__":
    main()

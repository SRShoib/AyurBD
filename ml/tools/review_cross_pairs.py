# ruff: noqa: E501  (embedded HTML/JS template)
"""Review page for cross-species near-copy pairs (perceptual-hash distance <= N).

Reads `data/processed/duplicates.csv` (written by `build_manifest`), keeps the pairs whose two
images carry different species labels, and writes one self-contained HTML page with both images
side by side (thumbnails embedded, so the page works from any folder). The reviewer picks
keep both / remove A / remove B / remove both per pair; choices are stored in the browser
(localStorage) and exported with a button as `cross_pair_decisions.csv`.

Nothing under `data/raw/` is touched. Decisions are applied through a versioned exclude
list in `ml/configs/`, never by editing the raw folders:

    python -m ml.tools.review_cross_pairs --max-distance 2
    python -m ml.tools.review_cross_pairs --apply cross_pair_decisions.csv

`--apply` refuses a decisions file that still has empty or `unsure` rows.
"""

from __future__ import annotations

import argparse
import base64
import html
import io
import json
from datetime import date
from pathlib import Path

import pandas as pd
from PIL import Image, ImageOps

THUMB = 360


def thumbnail_b64(path: Path, size: int = THUMB) -> str:
    """Return the image (EXIF-oriented, longest side `size`) as a base64 JPEG string."""
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        im.thumbnail((size, size))
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=80)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def select_pairs(dups: pd.DataFrame, max_distance: int) -> pd.DataFrame:
    """Cross-species pairs with phash distance <= `max_distance`, most similar first."""
    sel = dups[dups["cross_species"].astype(bool) & (dups["distance"] <= max_distance)]
    return sel.sort_values(["distance", "species_a", "species_b", "path_a"]).reset_index(drop=True)


def _card(side: str, path: str, species: str, source: str, root: Path) -> str:
    img = thumbnail_b64(root / path)
    return (
        f'<figure><img src="data:image/jpeg;base64,{img}" loading="lazy">'
        f"<figcaption><b>{side}: {html.escape(species)}</b><br>"
        f"{html.escape(source)}<br><small>{html.escape(Path(path).name)}</small></figcaption></figure>"
    )


def render(pairs: pd.DataFrame, root: Path, max_distance: float, metric: str = "phash") -> str:
    """Build the review page HTML.

    `metric` is "phash" (`distance` = Hamming distance, the 77-pair page) or "cosine" (`distance`
    = DINOv2 similarity, the near-copy audit page). The browser storage key and the exported file
    name differ per metric so two pages never share saved decisions.
    """
    cosine = metric == "cosine"
    key = "cross_pair_review_cosine_v1_" if cosine else "cross_pair_review_v1_"
    fname = "near_copy_cross_decisions.csv" if cosine else "cross_pair_decisions.csv"
    rows = []
    meta = []
    for i, r in pairs.iterrows():
        dist = round(float(r.distance), 4) if cosine else int(r.distance)
        label = f"DINOv2 similarity {dist:.3f}" if cosine else f"phash distance {dist}"
        meta.append({"id": i, "path_a": r.path_a, "path_b": r.path_b,
                     "species_a": r.species_a, "species_b": r.species_b,
                     "distance": dist})
        rows.append(
            f'<section id="p{i}"><h3>#{i + 1} &middot; {label} &middot; '
            f"{html.escape(r.species_a)} vs {html.escape(r.species_b)}</h3>"
            f'<div class="pair">{_card("A", r.path_a, r.species_a, r.source_a, root)}'
            f'{_card("B", r.path_b, r.species_b, r.source_b, root)}</div>'
            f'<div class="choices">'
            + "".join(
                f'<label><input type="radio" name="d{i}" value="{v}"> {t}</label>'
                for v, t in [("keep_both", "keep both"), ("remove_a", "remove A"),
                             ("remove_b", "remove B"), ("remove_both", "remove both"),
                             ("unsure", "unsure")]
            )
            + f'<input class="note" name="n{i}" placeholder="note (optional)"></div></section>'
        )
    return f"""<!doctype html><html><head><meta charset="utf-8">
<title>Cross-species near-copy pairs</title>
<style>
body{{font-family:system-ui,sans-serif;margin:0;background:#f4f4f2;color:#222}}
header{{position:sticky;top:0;background:#1f3d2b;color:#fff;padding:10px 20px;z-index:9}}
header button{{margin-left:12px;padding:5px 12px}}
section{{background:#fff;margin:14px 20px;padding:10px 16px;border-radius:6px}}
h3{{margin:4px 0 8px;font-size:15px}}
.pair{{display:flex;gap:16px;flex-wrap:wrap}}
figure{{margin:0;max-width:{THUMB}px}} img{{max-width:100%;border:1px solid #ccc}}
figcaption{{font-size:13px;margin-top:4px}}
.choices{{margin-top:8px;display:flex;gap:14px;align-items:center;flex-wrap:wrap}}
.note{{flex:1;min-width:180px;padding:3px}} section.done{{border-left:5px solid #3a8a55}}
</style></head><body>
<header><b>{len(pairs)} cross-species pairs ({"DINOv2 similarity &ge; " + str(max_distance) if cosine else "phash distance &le; " + str(max_distance)})</b>
<span id="count"></span>
<button onclick="exportCsv()">Download decisions (CSV)</button></header>
<p style="margin:10px 20px">Same photo (or near-copy) under two different species labels is a label
error or a shared background. Decide per pair. Decisions are saved in this browser as you go.</p>
{''.join(rows)}
<script>
const META={json.dumps(meta)};
const KEY="{key}"+META.length;
let S=JSON.parse(localStorage.getItem(KEY)||"{{}}");
function upd(){{const n=Object.values(S).filter(x=>x.d).length;
 document.getElementById("count").textContent=" - decided "+n+"/"+META.length;
 META.forEach(m=>document.getElementById("p"+m.id).classList.toggle("done",!!(S[m.id]&&S[m.id].d)));}}
META.forEach(m=>{{const s=S[m.id]||{{}};
 if(s.d){{const r=document.querySelector('input[name="d'+m.id+'"][value="'+s.d+'"]');if(r)r.checked=true;}}
 if(s.n)document.querySelector('input[name="n'+m.id+'"]').value=s.n;}});
document.addEventListener("change",e=>{{const t=e.target;const id=t.name.slice(1);
 S[id]=S[id]||{{}};if(t.name[0]=="d")S[id].d=t.value;else S[id].n=t.value;
 localStorage.setItem(KEY,JSON.stringify(S));upd();}});
document.addEventListener("input",e=>{{const t=e.target;if(t.name&&t.name[0]=="n"){{
 const id=t.name.slice(1);S[id]=S[id]||{{}};S[id].n=t.value;localStorage.setItem(KEY,JSON.stringify(S));}}}});
function q(x){{return '"'+String(x).replace(/"/g,'""')+'"';}}
function exportCsv(){{let o="path_a,path_b,species_a,species_b,distance,decision,note\\n";
 META.forEach(m=>{{const s=S[m.id]||{{}};o+=[m.path_a,m.path_b,m.species_a,m.species_b,m.distance,s.d||"",s.n||""].map(q).join(",")+"\\n";}});
 const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([o],{{type:"text/csv"}}));
 a.download="{fname}";a.click();}}
upd();
</script></body></html>"""


DECISIONS = {"keep_both", "remove_a", "remove_b", "remove_both"}


def decisions_to_excludes(decisions: pd.DataFrame, today: str | None = None) -> pd.DataFrame:
    """Turn the exported decisions into exclude-list rows (`path, reason, decided_by, date`).

    Raises ValueError if any pair is undecided or `unsure`, or has an unknown decision value.
    """
    dec = decisions["decision"].fillna("").astype(str)
    bad = decisions[~dec.isin(DECISIONS)]
    if len(bad):
        raise ValueError(f"{len(bad)} pairs are undecided or unsure (first: "
                         f"{bad['path_a'].iloc[0]}); decide them all before applying")
    today = today or date.today().isoformat()
    rows: dict[str, dict] = {}
    for r in decisions.itertuples():
        for side, other, sp, osp in (("a", r.path_b, r.species_a, r.species_b),
                                     ("b", r.path_a, r.species_b, r.species_a)):
            if r.decision in (f"remove_{side}", "remove_both"):
                path = r.path_a if side == "a" else r.path_b
                rows.setdefault(path, {
                    "path": path, "date": today,
                    "decided_by": str(getattr(r, "decided_by", "") or "researcher"),
                    "reason": f"cross-species near-copy ({sp} vs {osp}) of {other}"})
    cols = ["path", "reason", "decided_by", "date"]
    return pd.DataFrame(list(rows.values()), columns=cols).sort_values("path").reset_index(drop=True)


def main(argv: list[str] | None = None) -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--duplicates", default="data/processed/duplicates.csv")
    ap.add_argument("--max-distance", type=int, default=2)
    ap.add_argument("--root", default=".", help="folder the CSV paths are relative to")
    ap.add_argument("--out", default="data/processed/review/cross_species_pairs.html")
    ap.add_argument("--apply", nargs="+", default=None, metavar="DECISIONS_CSV",
                    help="write the exclude list from one or more exported decision files "
                         "and exit")
    ap.add_argument("--exclude-out", default="ml/configs/exclude_images.csv")
    args = ap.parse_args(argv)

    if args.apply:
        frames = [pd.read_csv(f) for f in args.apply]
        ex = decisions_to_excludes(pd.concat(frames, ignore_index=True))
        Path(args.exclude_out).parent.mkdir(parents=True, exist_ok=True)
        ex.to_csv(args.exclude_out, index=False, lineterminator="\n", encoding="utf-8")
        print(f"{len(ex)} images excluded -> {args.exclude_out}")
        return

    pairs = select_pairs(pd.read_csv(args.duplicates), args.max_distance)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render(pairs, Path(args.root), args.max_distance), encoding="utf-8")
    print(f"{len(pairs)} pairs -> {out}")


if __name__ == "__main__":
    main()

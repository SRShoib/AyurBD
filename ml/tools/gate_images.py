"""Images for the leaf-gate and open-set test (Phase 5), from license-safe public sources.

    python -m ml.tools.gate_images plan                   # check the list, counts; no downloads
    python -m ml.tools.gate_images download --split dev   # into data/raw/gate_eval/dev
    python -m ml.tools.gate_images review --split dev     # review page: sort and check by eye
    python -m ml.tools.gate_images apply <decisions.csv>
    # calibrate and freeze the gate, then the same three steps with --split test

Open Images and (for X-rays and scans of the test set) Wikimedia Commons give the non-plant
images, in categories (animals, people, documents, drawings,
X-rays and scans, ...; the category is written in the manifest and the test reports rejection
rates per category); iNaturalist gives candidates for the leaf and
whole-plant / flower sets. A person sorts the candidates and checks the non-plant images on the
review page (never the gate). The test images are not downloaded before the cut-off is frozen.
Every file is listed with its author, licence and page in `ml/configs/gate_eval_manifest.csv`. A
file already on disk is never overwritten."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import random
import re
import time
from html import unescape
from pathlib import Path

import httpx
import pandas as pd
import yaml
from PIL import Image

from backend.app.plant.gate import GateConfig, NotFrozenError, load_cutoff
from backend.app.settings import load_settings

SOURCES = Path("ml/configs/gate_eval_sources.yaml")
MANIFEST = Path("ml/configs/gate_eval_manifest.csv")
ROOT = Path("data/raw/gate_eval")
WORK = Path("data/processed/gate_eval")
PLAN_REPORT = Path("reports/tables/phase5/gate_sources.md")
PLANTS = Path("data/processed/kb/plants.jsonl")
LABEL_MAP = Path("data/label_map.csv")
MANIFEST_COLUMNS = ["file", "split", "set", "source", "class_or_taxon", "category", "image_url",
                    "page_url", "author", "licence", "sha256", "reviewed"]
SPLITS = ("dev", "test")
#: a generic client name: no personal contact details are sent
HEADERS = {"User-Agent": "leaf-gate-dataset/1.0"}
OI_CLASSES = "https://storage.googleapis.com/openimages/v7/oidv7-class-descriptions-boxable.csv"
OI_ALL_CLASSES = "https://storage.googleapis.com/openimages/v7/oidv7-class-descriptions.csv"
OI_ALL_LABELS = ("https://storage.googleapis.com/openimages/v7/"
                 "oidv7-val-annotations-human-imagelabels.csv")
OI_LABELS = ("https://storage.googleapis.com/openimages/v5/"
             "validation-annotations-human-imagelabels-boxable.csv")
OI_IMAGES = ("https://storage.googleapis.com/openimages/2018_04/validation/"
             "validation-images-with-rotation.csv")
OI_FILE = "https://open-images-dataset.s3.amazonaws.com/validation/{id}.jpg"
COMMONS_API = "https://commons.wikimedia.org/w/api.php"
COMMONS_PAUSE = 0.6  # seconds between calls
COMMONS_THUMB = 1024  # width asked for; a smaller original is returned as it is
COMMONS_PAGES = 6  # pages of 50 files read per category
#: licences taken from Wikimedia Commons: CC0, public domain, CC BY. No SA, NC or ND.
COMMONS_LICENCE = re.compile(r"^(CC0.*|Public domain.*|PD[- ].*|CC BY \d\.\d(?: [a-z]{2,3})?)$",
                             re.IGNORECASE)
COMMONS_EXT = {"image/jpeg": ".jpg", "image/png": ".png"}
INAT_API = "https://api.inaturalist.org/v1/observations"
INAT_PAUSE = 1.1  # seconds between calls; the API asks for at most about 60 a minute


def load_sources(path: Path = SOURCES) -> dict:
    """The class list."""
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def known_plants(plants: Path = PLANTS, label_map: Path = LABEL_MAP) -> set[str]:
    """Genus names (lower case) of every knowledge-base plant and every dataset label."""
    names = [json.loads(line)["scientific_name"]
             for line in plants.read_text(encoding="utf-8").splitlines() if line.strip()]
    labels = pd.read_csv(label_map)
    names += labels["scientific_name"].dropna().tolist()
    return {str(n).split()[0].lower() for n in names if str(n).split()}


def check_sources(sources: dict, genera: set[str]) -> list[str]:
    """Problems with the list: a taxon of a known genus, or a class in both splits."""
    out = []
    taxa = sources["inaturalist"]
    for split in ("dev", "test"):
        out += [f"{t}: genus is in the knowledge base or the model's labels"
                for t in taxa[split]["taxa"] if t.split()[0].lower() in genera]
    both = set(oi_classes(sources["openimages"]["dev"])) & set(oi_classes(
        sources["openimages"]["test"]))
    both |= set(taxa["dev"]["taxa"]) & set(taxa["test"]["taxa"])
    out += [f"{name}: in both dev and test" for name in sorted(both)]
    shared = ({t.split()[0] for t in taxa["dev"]["taxa"]}
              & {t.split()[0] for t in taxa["test"]["taxa"]})
    out += [f"genus {g}: in both dev and test" for g in sorted(shared)]
    leaves = taxa.get("leaves", {}).get("taxa", [])
    used = {t.split()[0].lower() for s in ("dev", "test") for t in taxa[s]["taxa"]}
    out += [f"{t}: a leaf-positive taxon shares its genus with a dev or test taxon"
            for t in leaves if t.split()[0].lower() in used]
    return out


def oi_listing(spec: dict) -> list[tuple[str, str, int]]:
    """(category, class, images per class) of one Open Images split, in file order."""
    # a key ending in 2 (`animals2`) adds classes to the category of the same name
    return [(cat.removesuffix("2"), name, int(block["per_class"]))
            for cat, block in spec["categories"].items() for name in block["classes"]]


def oi_classes(spec: dict) -> list[str]:
    """The Open Images classes of one split."""
    return [name for _, name, _ in oi_listing(spec)]


def plan_text(sources: dict) -> str:
    """The class list and counts, for approval before anything is downloaded."""
    oi, inat = sources["openimages"], sources["inaturalist"]
    lines = ["# Gate and open-set test images (planned, nothing downloaded by this step)", "",
             "| set | split | source | classes or taxa | images |", "|---|---|---|---|---|"]
    for split in ("dev", "test"):
        for cat, block in oi[split]["categories"].items():
            lines.append(f"| non-plant: {cat} | {split} | Open Images, CC BY 2.0 | "
                         f"{', '.join(block['classes'])} | "
                         f"up to {len(block['classes']) * block['per_class']} |")
        block = inat[split]
        lines.append(f"| plant candidates | {split} | iNaturalist, {', '.join(inat['licences'])} "
                     f"| {', '.join(block['taxa'])} | up to "
                     f"{len(block['taxa']) * block['candidates_per_taxon']} |")
    block = inat.get("leaves")
    if block:
        lines.append(f"| gate leaf positives (natural background) | dev | iNaturalist, "
                     f"{', '.join(inat['licences'])} | {len(block['taxa'])} taxa | up to "
                     f"{len(block['taxa']) * block['candidates_per_taxon']} candidates |")
    for split, block in sources.get("wikimedia", {}).items():
        if split in SPLITS:
            lines.append(f"| non-plant: xray | {split} | Wikimedia Commons, CC0, public domain, "
                         f"CC BY | {', '.join(block['categories'].values())} | up to "
                         f"{len(block['categories']) * block['candidates_per_category']} "
                         "candidates |")
    lines += ["", f"Targets after review: {sources['targets']}", "",
              f"Files go to `{ROOT.as_posix()}/<split>/<set>/`; the manifest is "
              f"`{MANIFEST.as_posix()}`."]
    return "\n".join(lines) + "\n"


def licence_of(code: str | None) -> str | None:
    """`cc0` or `cc-by` as written in the manifest; None for anything else."""
    return {"cc0": "CC0 1.0", "cc-by": "CC BY 4.0"}.get((code or "").lower())


def inat_photos(results: list[dict], allowed: list[str]) -> list[dict]:
    """The first photo of each observation, one observation per observer, allowed licences only."""
    seen, out = set(), []
    for obs in results:
        observer = (obs.get("user") or {}).get("id")
        photos = obs.get("photos") or []
        if not photos or observer in seen:
            continue
        code = (photos[0].get("license_code") or "").lower()
        if code not in allowed or licence_of(code) is None:
            continue
        seen.add(observer)
        out.append({"id": photos[0]["id"],
                    "image_url": photos[0]["url"].replace("/square.", "/large."),
                    "page_url": obs.get("uri") or "",
                    "author": photos[0].get("attribution") or "", "licence": licence_of(code)})
    return out


def of_genus(results: list[dict], taxon: str) -> list[dict]:
    """Observations identified within the asked genus (a name search can match other things)."""
    genus = taxon.split()[0].lower()
    return [o for o in results
            if str((o.get("taxon") or {}).get("name", "")).lower().split()[:1] == [genus]]


def pick_openimages(labels: pd.DataFrame, names: dict[str, str], classes: list[str],
                    per_class: int, excluded: list[str], taken: set[str], seed: int
                    ) -> dict[str, list[str]]:
    """Image ids per class: positive label, no excluded label, each image used once."""
    positive = labels[labels["Confidence"] == 1]
    by_name = {v: k for k, v in names.items()}
    unknown = [c for c in [*classes, *excluded] if c not in by_name]
    if unknown:
        raise ValueError(f"not Open Images boxable classes: {unknown}")
    banned = set(positive[positive["LabelName"].isin([by_name[c] for c in excluded])]["ImageID"])
    out = {}
    for name in classes:
        ids = sorted(set(positive[positive["LabelName"] == by_name[name]]["ImageID"])
                     - banned - taken)
        random.Random(f"{seed}-{name}").shuffle(ids)
        out[name] = ids[:per_class]
        taken.update(out[name])
    return out


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_")


def read_manifest(path: Path = MANIFEST) -> dict[str, dict]:
    """Rows of the manifest by file."""
    if not path.exists():
        return {}
    with path.open(encoding="utf-8", newline="") as f:
        return {r["file"]: {"category": "", **r} for r in csv.DictReader(f)}


def write_manifest(rows: dict[str, dict], path: Path = MANIFEST) -> None:
    """Write the manifest, sorted by file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        writer.writerows(rows[k] for k in sorted(rows))


def add_row(rows: dict[str, dict], row: dict) -> None:
    """Add a downloaded file. A file already listed keeps its review; a changed one is an error."""
    old = rows.get(row["file"])
    if old is not None:
        if old["sha256"] != row["sha256"]:
            raise ValueError(f"{row['file']} differs from the file listed in the manifest")
        return
    rows[row["file"]] = {**row, "reviewed": ""}


def changed_files(rows: list[dict], root: Path = ROOT) -> list[str]:
    """Listed files that are missing or no longer the ones that were downloaded."""
    return [r["file"] for r in rows
            if not (root / r["file"]).is_file()
            or hashlib.sha256((root / r["file"]).read_bytes()).hexdigest() != r["sha256"]]


def rows_sha256(rows: list[dict]) -> str:
    """Identifies a set of files with their labels."""
    text = "\n".join(sorted(f"{r['file']},{r['set']},{r['sha256']}" for r in rows))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def save_image(client, url: str, target: Path) -> str | None:
    """Download one image if it is not there; return its sha256, or None if it cannot be read."""
    if not target.exists():
        reply = None
        for attempt in range(3):  # a dropped connection is tried again
            try:
                reply = client.get(url)
                break
            except httpx.TransportError:
                time.sleep(2 * (attempt + 1))
        if reply is None or reply.status_code != 200:
            return None
        try:
            Image.open(io.BytesIO(reply.content)).load()
        except Exception:  # a truncated or non-image reply
            return None
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as f:  # never overwrite
            f.write(reply.content)
    return hashlib.sha256(target.read_bytes()).hexdigest()


def _meta(client, url: str) -> pd.DataFrame:
    target = ROOT / "_meta" / url.rsplit("/", 1)[1]
    if not target.exists():
        reply = client.get(url)
        reply.raise_for_status()
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as f:
            f.write(reply.content)
    return pd.read_csv(target)


def category_of(sources: dict, row: dict) -> str:
    """The category of a manifest row: `plant` for iNaturalist, else its Open Images category."""
    if row["source"] == "inaturalist":
        return "plant"
    for split in SPLITS:
        for cat, name, _ in oi_listing(sources["openimages"][split]):
            if name == row["class_or_taxon"]:
                return cat
    return ""


def fill_categories(sources: dict, rows: dict[str, dict]) -> None:
    """Give rows listed before categories existed their category."""
    for r in rows.values():
        if not r.get("category"):
            r["category"] = category_of(sources, r)


def download_openimages(client, sources: dict, rows: dict[str, dict], split: str) -> None:
    """The non-plant images of one split. A class that is a boxable Open Images class is picked
    from the boxable label file as before; any other class (Selfie, Screenshot, X-ray, ...) from
    the full image-level label file."""
    boxable_names = set(_meta(client, OI_CLASSES)["DisplayName"])
    classes = _meta(client, OI_ALL_CLASSES)
    names = dict(zip(classes["LabelName"], classes["DisplayName"], strict=True))
    labels = _meta(client, OI_LABELS)
    both = pd.concat([labels, _meta(client, OI_ALL_LABELS)]).drop_duplicates()
    images = _meta(client, OI_IMAGES).set_index("ImageID")
    spec = sources["openimages"]
    # no class in both splits and no image in both (an image may carry a label of a class of
    # the other split: for people, documents and drawings such labels co-occur everywhere)
    excluded = list(spec["exclude_labels"])
    taken = {r["file"].rsplit("_", 1)[1].removesuffix(".jpg") for r in rows.values()
             if r["source"] == "openimages"}
    done = {r["class_or_taxon"] for r in rows.values()
            if r["source"] == "openimages" and r["split"] == split}
    for category, name, per_class in oi_listing(spec[split]):
        if name in done:  # a class already downloaded is never picked again
            continue
        table = labels if name in boxable_names else both
        picked = pick_openimages(table, names, [name], per_class, excluded, taken,
                                 sources["seed"])
        saved = 0
        for image_id in picked[name]:
            info = images.loc[image_id]
            if "creativecommons.org/licenses/by/" not in str(info["License"]):
                continue
            file = f"{split}/non_plant/{_slug(name)}_{image_id}.jpg"
            url = OI_FILE.format(id=image_id)
            sha = save_image(client, url, ROOT / file)
            if sha:
                saved += 1
                add_row(rows, {"file": file, "split": split, "set": "non_plant",
                               "source": "openimages", "class_or_taxon": name,
                               "category": category, "image_url": url,
                               "page_url": info["OriginalLandingURL"],
                               "author": info["Author"], "licence": "CC BY 2.0", "sha256": sha})
        print(f"openimages {split} {category}/{name}: {saved} of {per_class}", flush=True)
        write_manifest(rows)


def _inat_taxa(client, spec: dict, rows: dict[str, dict], split: str, taxa: list[str],
               wanted: int, category: str, extra: dict | None) -> None:
    """Candidate photos of some taxa. `extra` adds API filters (an annotation); if they leave too
    few photos the rest are taken without them."""
    for taxon in taxa:
        found: list[dict] = []
        for params in ([extra, None] if extra else [None]):
            time.sleep(INAT_PAUSE)
            reply = client.get(INAT_API, params={
                "taxon_name": taxon, "photo_license": ",".join(spec["licences"]),
                "quality_grade": "research", "photos": "true", "per_page": wanted * 3,
                "order_by": "votes", **(params or {})})
            reply.raise_for_status()
            more = inat_photos(of_genus(reply.json()["results"], taxon), spec["licences"])
            found += [p for p in more if p["id"] not in {q["id"] for q in found}]
            if len(found) >= wanted:
                break
        saved = 0
        for p in found[:wanted]:
            file = f"{split}/candidates/{_slug(taxon)}_{p['id']}.jpg"
            sha = save_image(client, p["image_url"], ROOT / file)
            if sha:
                saved += 1
                add_row(rows, {"file": file, "split": split, "set": "candidate",
                               "source": "inaturalist", "class_or_taxon": taxon,
                               "category": category, "image_url": p["image_url"],
                               "page_url": p["page_url"],
                               "author": p["author"], "licence": p["licence"], "sha256": sha})
        print(f"inaturalist {split} {category} {taxon}: {saved} of {wanted}", flush=True)
        write_manifest(rows)


def download_inaturalist(client, sources: dict, rows: dict[str, dict], split: str) -> None:
    """Candidate photos of one split; `set` stays `candidate` until the review is applied. The
    development split also gets candidates for leaf positives on natural backgrounds."""
    spec = sources["inaturalist"]
    count: dict[str, int] = {}
    for r in rows.values():
        if r["split"] == split:
            count[r["class_or_taxon"]] = count.get(r["class_or_taxon"], 0) + 1
    wanted = spec[split]["candidates_per_taxon"]
    _inat_taxa(client, spec, rows, split,
               [t for t in spec[split]["taxa"] if count.get(t, 0) < wanted], wanted, "plant",
               None)
    leaves = spec.get("leaves")
    if split == "dev" and leaves:
        wanted = leaves["candidates_per_taxon"]
        _inat_taxa(client, spec, rows, split,
                   [t for t in leaves["taxa"] if count.get(t, 0) < wanted], wanted,
                   "natural_leaf", leaves.get("annotation"))


def commons_licence(meta: dict) -> str | None:
    """The licence of a Commons file if it is CC0, public domain or CC BY, else None."""
    short = ((meta.get("LicenseShortName") or {}).get("value") or "").strip()
    if (meta.get("NonFree") or {}).get("value") or not COMMONS_LICENCE.match(short):
        return None
    return short


def _plain(html: str) -> str:
    """Text of an HTML snippet from the Commons metadata."""
    return re.sub(r"\s+", " ", unescape(re.sub(r"<[^>]+>", " ", html or ""))).strip()


def commons_files(pages: list[dict]) -> list[dict]:
    """Usable files of one API answer: JPEG or PNG, an allowed licence, an author named."""
    out = []
    for page in pages:
        info = (page.get("imageinfo") or [{}])[0]
        meta = info.get("extmetadata") or {}
        licence = commons_licence(meta)
        author = _plain((meta.get("Artist") or {}).get("value", ""))
        if licence is None or info.get("mime") not in COMMONS_EXT or not author:
            continue
        out.append({"id": page["pageid"], "title": page["title"], "licence": licence,
                    "author": author, "image_url": info.get("thumburl") or info["url"],
                    "page_url": info.get("descriptionurl", ""), "mime": info["mime"]})
    return sorted(out, key=lambda f: f["id"])


def commons_candidates(client, category: str) -> list[dict]:
    """Usable files of a Commons category (the first pages only; metadata, no image bytes)."""
    found, cont = [], {}
    for _ in range(COMMONS_PAGES):
        time.sleep(COMMONS_PAUSE)
        reply = client.get(COMMONS_API, params={
            "format": "json", "action": "query", "generator": "categorymembers",
            "gcmtitle": category, "gcmtype": "file", "gcmlimit": 50, "prop": "imageinfo",
            "iiprop": "url|mime|extmetadata", "iiurlwidth": COMMONS_THUMB,
            "iiextmetadatafilter": "LicenseShortName|Artist|NonFree", **cont})
        reply.raise_for_status()
        data = reply.json()
        found += commons_files(list((data.get("query") or {}).get("pages", {}).values()))
        if "continue" not in data:
            break
        cont = data["continue"]
    return found


def download_wikimedia(sources: dict, rows: dict[str, dict], split: str, check: bool) -> None:
    """X-rays and scans of one split from Wikimedia Commons. `check` only lists how many usable
    files each category has. The client name carries the contact string given in the sources."""
    spec = sources.get("wikimedia", {}).get(split)
    if spec is None:
        return
    headers = {"User-Agent": sources["wikimedia"]["user_agent"]}
    used = {Path(r["file"]).stem.rsplit("_", 1)[1] for r in rows.values()
            if r["source"] == "wikimedia"}
    have = {r["class_or_taxon"] for r in rows.values()
            if r["source"] == "wikimedia" and r["split"] == split}
    with httpx.Client(headers=headers, timeout=60, follow_redirects=True) as client:
        for category, part in spec["categories"].items():
            if part in have and not check:
                continue
            usable = [f for f in commons_candidates(client, category)
                      if str(f["id"]) not in used]
            ids = sorted(usable, key=lambda f: f["id"])
            random.Random(f"{sources['seed']}-{category}").shuffle(ids)
            saved = 0
            for f in ([] if check else ids):
                if saved == spec["candidates_per_category"]:
                    break
                file = f"{split}/non_plant/xray_{_slug(part)}_{f['id']}{COMMONS_EXT[f['mime']]}"
                time.sleep(COMMONS_PAUSE)
                sha = save_image(client, f["image_url"], ROOT / file)
                if sha:
                    saved += 1
                    used.add(str(f["id"]))
                    add_row(rows, {"file": file, "split": split, "set": "non_plant",
                                   "source": "wikimedia", "class_or_taxon": part,
                                   "category": "xray", "image_url": f["image_url"],
                                   "page_url": f["page_url"], "author": f["author"],
                                   "licence": f["licence"], "sha256": sha})
            print(f"wikimedia {split} {part}: {len(usable)} usable files"
                  + ("" if check else f", {saved} saved"), flush=True)
            if not check:
                write_manifest(rows)


CHOICES = {
    "inaturalist": (("leaf", "single leaf"), ("whole_plant", "whole plant / flower"),
                    ("drop", "unusable")),
    "openimages": (("non_plant", "no plant leaf in it"), ("drop", "shows a plant: drop")),
    "wikimedia": (("non_plant", "an X-ray or medical scan"), ("drop", "drop")),
}


#: X-ray and scan images are confirmed as such (the set stays `non_plant`)
XRAY_CHOICES = (("non_plant", "an X-ray or medical scan"),
                ("drop", "not a medical scan, or a plant is visible: drop"))


def review_page(rows: list[dict], split: str, moved: frozenset[str] = frozenset()) -> str:
    """One card per image with its choices; the button saves a decisions CSV. Images of a class
    in `moved` (now a class of the other split) are preselected as `drop`."""
    cards = []
    for i, r in enumerate(rows):
        src = Path("../../raw/gate_eval") / r["file"]
        done = r.get("reviewed") == "yes"
        gone = r["class_or_taxon"] in moved and not done
        choices = "".join(
            f'<label><input type="radio" name="c{i}" value="{v}"'
            f'{" checked" if (done and r["set"] == v) or (gone and v == "drop") else ""}>'
            f"{t}</label> "
            for v, t in (XRAY_CHOICES if r.get("category") == "xray" else CHOICES[r["source"]]))
        label = r["class_or_taxon"] + (f" ({r['category']})" if r.get("category") else "")
        if gone:
            label += " - class moved to the test list: drop"
        group = ("leaf" if r["source"] == "inaturalist"
                 else "xray" if r.get("category") == "xray" else "non_plant")
        cards.append(f'<figure data-file="{r["file"]}" data-group="{group}">'
                     f'<img loading="lazy" src="{src.as_posix()}">'
                     f'<figcaption>{label}<br>{choices}</figcaption></figure>')
    return (
        "<!doctype html><meta charset='utf-8'><title>Gate images</title>"
        "<style>body{font:14px sans-serif}figure{display:inline-block;width:280px;margin:6px;"
        "vertical-align:top}img{width:280px;height:280px;object-fit:contain;background:#eee}"
        "#bar{position:fixed;top:0;left:0;right:0;background:#fff;border-bottom:1px solid #ccc;"
        "padding:6px 8px;z-index:9}#bar button{padding:6px 10px;margin-right:6px}"
        "body{padding-top:48px}</style>"
        f"<h3>{split} images ({len(rows)}). Mark every one.</h3>"
        "<p>single leaf = one leaf (or one compound leaf) is the clear subject. whole plant = "
        "a plant, tree, branch with many leaves or a flower. unusable = neither. For the other "
        "images: drop one if plant leaves are visible in it. Category natural_leaf: single leaf = "
        "one leaf or a sprig of a few leaves is the clear subject, on any background (grass, soil, "
        "a hand); whole plant = flowers, a bush or a view of many plants; unusable = neither. "
        "Images of the category xray: confirm "
        "that each is an X-ray or medical scan, and drop any with a visible patient name or "
        "number.</p>"
        "<div id='bar'>"
        "<button onclick=\"setAll('non_plant','non_plant')\">Non-plant: set all unsorted to "
        "'no plant leaf'</button>"
        "<button onclick=\"setAll('xray','non_plant')\">X-ray: set all unsorted to "
        "'X-ray/scan'</button>"
        "<button disabled title='no default: sort each leaf photo'>iNaturalist leaves: no "
        "default</button>"
        "<button onclick='save()'><b>Save decisions</b></button>"
        "<span id='left'></span></div>" + "".join(cards) +
        "<script>function count(){const n={};document.querySelectorAll('figure').forEach(f=>{"
        "if(!f.querySelector('input:checked')){n[f.dataset.group]=(n[f.dataset.group]||0)+1}});"
        "document.getElementById('left').textContent=' unsorted: non-plant '+(n.non_plant||0)+"
        "', X-ray '+(n.xray||0)+', leaves '+(n.leaf||0)}"
        "function setAll(group,value){document.querySelectorAll('figure[data-group='+group+']')"
        ".forEach(f=>{if(!f.querySelector('input:checked')){const r=f.querySelector("
        "'input[value='+value+']');if(r)r.checked=true}});count()}"
        "document.addEventListener('change',count);count();"
        "function save(){let t='file,set\\n',left=0;document.querySelectorAll('figure')"
        ".forEach(f=>{const c=f.querySelector('input:checked');if(c)t+=f.dataset.file+','+"
        "c.value+'\\n';else left++});if(left)alert(left+' images are not marked yet');"
        "const a=document.createElement('a');a.href=URL.createObjectURL("
        "new Blob([t],{type:'text/csv'}));"
        f"a.download='gate_eval_review_{split}.csv';a.click()}}</script>"
    )


def apply_review(rows: dict[str, dict], decisions: pd.DataFrame) -> dict[str, int]:
    """Write each decision into the manifest; files stay where they are."""
    unknown = [f for f in decisions["file"] if f not in rows]
    if unknown:
        raise ValueError(f"files not in the manifest: {unknown[:5]}")
    for file, label in zip(decisions["file"], decisions["set"], strict=True):
        allowed = {v for v, _ in CHOICES[rows[file]["source"]]}
        if label not in allowed:
            raise ValueError(f"{file}: {label!r} is not one of {sorted(allowed)}")
    for file, label in zip(decisions["file"], decisions["set"], strict=True):
        rows[file]["set"], rows[file]["reviewed"] = label, "yes"
    counts: dict[str, int] = {}
    for r in rows.values():
        state = r["set"] if r.get("reviewed") == "yes" else "not_reviewed"
        key = f"{r['split']}/{state}"
        counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items()))


def frozen_gate_exists() -> bool:
    """True once a cut-off has been frozen for the gate as it is now (same head and model)."""
    config_path = load_settings().gate_config
    try:
        load_cutoff(config_path, GateConfig.load(config_path))
    except (NotFrozenError, ValueError, OSError):
        return False
    return True


def main(argv: list[str] | None = None) -> None:
    """plan | download | review | apply <decisions.csv>."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("step", choices=["plan", "download", "review", "apply"])
    ap.add_argument("decisions", nargs="?", type=Path, help="the review page's CSV (for apply)")
    ap.add_argument("--split", choices=SPLITS, help="for download and review")
    ap.add_argument("--check", action="store_true",
                    help="Wikimedia only: count usable files per category, download nothing")
    ap.add_argument("--only", choices=["openimages", "inaturalist", "wikimedia"],
                    help="download one source only (default: both)")
    a = ap.parse_args(argv)
    sources = load_sources()
    problems = check_sources(sources, known_plants())
    if problems:
        raise SystemExit("fix gate_eval_sources.yaml:\n  " + "\n  ".join(problems))
    if a.step in ("download", "review"):
        if a.split is None:
            raise SystemExit("give --split dev or --split test")
        if a.check and a.only != "wikimedia":
            raise SystemExit("--check works with --only wikimedia")
        # --check reads file lists and licences only, never an image
        if a.split == "test" and not a.check and not frozen_gate_exists():
            raise SystemExit("freeze the gate first: test images are not looked at before that")
    if a.step == "plan":
        PLAN_REPORT.parent.mkdir(parents=True, exist_ok=True)
        PLAN_REPORT.write_text(plan_text(sources), encoding="utf-8")
        print(plan_text(sources))
    elif a.step == "download":
        rows = read_manifest()
        with httpx.Client(headers=HEADERS, timeout=60, follow_redirects=True) as client:
            if a.only in (None, "openimages"):
                download_openimages(client, sources, rows, a.split)
            if a.only in (None, "inaturalist"):
                download_inaturalist(client, sources, rows, a.split)
        if a.only in (None, "wikimedia"):
            download_wikimedia(sources, rows, a.split, a.check)
        fill_categories(sources, rows)
        write_manifest(rows)
        print(f"{len(rows)} files listed in {MANIFEST}")
    elif a.step == "apply":
        if a.decisions is None:
            raise SystemExit("give the decisions CSV saved by the review page")
        rows = read_manifest()
        print(apply_review(rows, pd.read_csv(a.decisions)))
        write_manifest(rows)
    else:
        rows = sorted((r for r in read_manifest().values() if r["split"] == a.split),
                      key=lambda r: (r["source"], r.get("category", ""), r["file"]))
        out = WORK / f"review_{a.split}.html"
        out.parent.mkdir(parents=True, exist_ok=True)
        moved = frozenset(r["class_or_taxon"] for r in rows if r["source"] == "openimages"
                          and r["class_or_taxon"] not in oi_classes(
                              sources["openimages"][a.split]))
        out.write_text(review_page(rows, a.split, moved), encoding="utf-8")
        print(f"{len(rows)} images -> {out}")


if __name__ == "__main__":
    main()

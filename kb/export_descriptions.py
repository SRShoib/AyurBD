"""Export leaf descriptions of the image-model species to `data/processed/descriptions.json`.

Sources: MPBD `description` and APB Vol. IV/V `General Description` + `Macroscopic
Description`, read from the staging files. Text is copied verbatim; for each source entry the
sentences whose subject is the leaf are selected (they start with leaf, leaves, leaflet,
petiole, lamina, blade or foliage, after at most two words such as "The young"). If a
description has no leaf sentence, the entry is still written with `text = ""`, so the gap is
visible.

Text files `data/raw/descriptions/<Genus_species>__<SOURCE>.txt` (SOURCE: FOC, NYBG, NParks or
ICRAF) add one entry each, after any staged entries (which they never change): the first
line is `Source: <citation>`, the rest is leaf text chosen by hand. That text is used in full (no
leaf-sentence filter); a leading `Genus (...):` label goes into the citation. These entries also
carry `citation`, and need a page in the citation or a URL in
`kb/config/description_urls.yaml`.

Output (one list per species, one entry per source):
{"Centella asiatica": [{"text": <leaf sentences>, "full_text": <whole description>,
                        "source_id": "MPBD", "page": null, "url": "https://..."}], ...}

Species with no description at all are written to
`data/processed/species_without_description.txt`.

Usage: python -m kb.export_descriptions [--config kb/config/sources.yaml]
           [--text-dir data/raw/descriptions]
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import yaml

from kb.config import KBConfig, load_config
from kb.species import load_classes
from kb.staging import read_staged

_LEAF_START = re.compile(
    r"^(lea(?:f|ves|flets?)|petioles?|lamina|blades?|foliage)\b", re.I)
# Words that may precede the leaf term at the start of a leaf sentence ("The young leaves ...").
_LEAD_WORDS = {"the", "young", "old", "older", "mature", "upper", "lower", "basal", "cauline",
               "fresh", "dried", "compound", "simple", "its", "their"}
_SENT = re.compile(r"(?<=[.;])\s*(?=[A-Z])|(?<=[.;])\s+")
# A split after one of these is not a sentence end ("c. 10 cm", "O. basilicum", "var. x").
_ABBREV = re.compile(
    r"(?:\b(?:c|ca|cm|mm|var|subsp|fig|figs|fl|fr|sp|spp|no|approx|e\.g|i\.e|viz)|\b[A-Z])\.$",
    re.I)


def split_sentences(text: str) -> list[str]:
    """Split at '.'/';' boundaries, but not after common abbreviations or initials."""
    out: list[str] = []
    for piece in (p.strip() for p in _SENT.split(text) if p and p.strip()):
        if out and _ABBREV.search(out[-1]):
            out[-1] = f"{out[-1]} {piece}"
        else:
            out.append(piece)
    return out


def is_leaf_sentence(sentence: str) -> bool:
    """True if the sentence is about the leaf: it starts with a leaf term (after at most two
    lead words such as 'The young'), so 'Flowers in axils of fallen leaves' is excluded."""
    words = sentence.split()
    for skip in range(3):
        if skip and (len(words) < skip or words[skip - 1].lower() not in _LEAD_WORDS):
            break
        if _LEAF_START.match(" ".join(words[skip:])):
            return True
    return False


def leaf_sentences(text: str) -> str:
    """The sentences of `text` whose subject is the leaf, joined with spaces (verbatim)."""
    return " ".join(s for s in split_sentences(text) if is_leaf_sentence(s))


def _mpbd_entries(cfg: KBConfig, classes: set[str]) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    for st in read_staged(cfg.processed_dir / "staging" / "MPBD.jsonl"):
        name = st.record.scientific_name
        if name not in classes:
            continue
        rows = st.raw_text if isinstance(st.raw_text, list) else [st.raw_text]
        for row in rows:
            desc = (row.get("description") or "").strip()
            if desc:
                out.setdefault(name, []).append({
                    "text": leaf_sentences(desc), "full_text": desc, "source_id": "MPBD",
                    "page": None, "url": row["source_url"]})
    return out


def _apb_entries(cfg: KBConfig, classes: set[str]) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    for sid in ("APB_BD_V4", "APB_BD_V5"):
        for st in read_staged(cfg.processed_dir / "staging" / f"{sid}.jsonl"):
            name = st.record.scientific_name
            if name not in classes:
                continue
            secs = st.aux["sections"]
            for head in ("General Description", "Macroscopic Description"):
                sec = secs.get(head)
                if sec and sec["text"]:
                    out.setdefault(name, []).append({
                        "text": leaf_sentences(sec["text"]), "full_text": sec["text"],
                        "source_id": sid, "page": sec["page"], "url": None,
                        "section": head, "raw_text_ref": f"{sid}/p{sec['pdf_page']:04d}"})
    return out


_TEXT_SOURCES = {"FOC": "FOC", "NYBG": "NYBG", "NParks": "NPARKS", "ICRAF": "ICRAF_AFT"}
_GENUS_LABEL = re.compile(r"^(Genus \([^)]*\):)\s*")
_PAGES = re.compile(r"\bpp?\.\s*(\d+(?:,\s*\d+)*)")
TEXT_DIR = Path("data/raw/descriptions")
URL_FILE = Path("kb/config/description_urls.yaml")


def read_description_file(path: Path, url: str | None = None) -> dict[str, Any]:
    """The entry of one hand-supplied file: citation on the first line, then the leaf text."""
    tag = path.stem.split("__")[-1]
    if tag not in _TEXT_SOURCES:
        raise ValueError(f"{path.name}: unknown source {tag!r}; use {sorted(_TEXT_SOURCES)}")
    first, *rest = path.read_text(encoding="utf-8-sig").strip().splitlines()
    if not first.startswith("Source: "):
        raise ValueError(f"{path.name}: the first line must start with 'Source: '")
    citation = first.removeprefix("Source: ").strip()
    pages = _PAGES.search(citation)
    body = [line.strip() for line in rest if line.strip()]
    text = []
    for line in body:
        label = _GENUS_LABEL.match(line)
        if label:
            citation = f"{citation}; {label.group(1)}"
            line = line[label.end():]
        text.append(line)
    if not text:
        raise ValueError(f"{path.name}: no description text")
    if not pages and not url:
        raise ValueError(f"{path.name}: no page in the citation and no URL in {URL_FILE.name}")
    return {"text": " ".join(text), "full_text": " ".join(body),
            "source_id": _TEXT_SOURCES[tag], "page": pages.group(1) if pages else None,
            "url": url, "citation": citation}


def _file_entries(text_dir: Path, url_file: Path,
                  classes: set[str]) -> dict[str, list[dict[str, Any]]]:
    urls = yaml.safe_load(url_file.read_text(encoding="utf-8")) if url_file.exists() else {}
    out: dict[str, list[dict[str, Any]]] = {}
    for path in sorted(text_dir.glob("*.txt")):
        name = path.stem.split("__")[0].replace("_", " ")
        if name not in classes:
            raise ValueError(f"{path.name}: {name!r} is not one of the classes")
        out.setdefault(name, []).append(read_description_file(path, (urls or {}).get(path.name)))
    return out


def export_descriptions(cfg: KBConfig, text_dir: Path | None = None
                        ) -> tuple[dict[str, list[dict[str, Any]]], list[str]]:
    """Collect descriptions for every class; return (descriptions, species without any)."""
    classes = load_classes(cfg.classes)
    found: dict[str, list[dict[str, Any]]] = {c: [] for c in classes}
    for part in (_apb_entries(cfg, set(classes)), _mpbd_entries(cfg, set(classes))):
        for name, entries in part.items():
            found[name] += entries  # APB (official) first, then MPBD
    files = _file_entries(text_dir or cfg.root / TEXT_DIR, cfg.root / URL_FILE, set(classes))
    for name, entries in files.items():
        found[name] += entries  # after the staged entries, which stay as they are
    missing = [c for c in classes if not found[c]]
    return {c: e for c, e in found.items() if e}, missing


def main() -> None:
    """CLI: write descriptions.json and species_without_description.txt."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="kb/config/sources.yaml")
    ap.add_argument("--text-dir", default=None, help=f"default {TEXT_DIR.as_posix()}")
    args = ap.parse_args()
    cfg = load_config(args.config)
    desc, missing = export_descriptions(cfg, Path(args.text_dir) if args.text_dir else None)
    out = cfg.root / "data" / "processed" / "descriptions.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(desc, ensure_ascii=False, indent=2, sort_keys=True),
                   encoding="utf-8")
    (out.parent / "species_without_description.txt").write_text(
        "".join(f"{m}\n" for m in missing), encoding="utf-8")
    no_leaf = [s for s, es in desc.items() if not any(e["text"] for e in es)]
    print(f"{out}: {len(desc)} species, {sum(len(v) for v in desc.values())} entries; "
          f"without any description: {missing}; without a leaf sentence: {no_leaf}")


if __name__ == "__main__":
    main()

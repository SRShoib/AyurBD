"""MPBD (`mpbd_plants.csv`, 730 rows) -> Plant records with traditional uses in Bangladesh.

Copy-only: names and ailments are verbatim items from the CSV. Facts:
- `bangla_name` mixes romanised Bangla names, region-tagged names ("Beda (Mymensingh)") and
  tribal-language names ("Mra (Khumi)"). Tribal names have no schema field and go to `aux`.
- `disease` is MPBD's ailment list; it is cut at 255 characters in some rows, so a cut-off
  last item is dropped and flagged. `traditional_uses` (prose, often cut at 255) is kept as
  raw text. `parts_used` and `local_names` are empty in the CSV.
- Rows for the same species are merged; names map to the label map's canonical name when
  the label map lists them.

Usage: python -m kb.ingest.mpbd [--config kb/config/sources.yaml]
"""

from __future__ import annotations

import argparse
import re
from collections import OrderedDict

import pandas as pd

from kb.config import KBConfig, load_config
from kb.registry import IdRegistry
from kb.schema import Plant, SourceRef, TraditionalUse
from kb.species import LabelEntry, canonical_genus_species, load_classes, load_label_lookup
from kb.staging import Staged, write_staged
from kb.textnorm import clean_spaces, species_key

SOURCE_ID = "MPBD"
MAX_FIELD = 255  # MPBD text fields are cut at this length

TRIBAL = frozenset("""
marma mara chakma garo garoa tanchangya tanchunga tanchayga tonchangya tonchonga mogh murong
murang muromg chak rakhaing rakhain khumi bawm bowm bwam bawn baum tripura tipra tipura khasia
santal munda lushai lusai hajong pangkhoa pangkhua lalong dalu barma monipuri bishnopriya
""".split())
_PAREN = re.compile(r"\(([^)]*)\)")


def split_top_level(text: str, seps: str = ",;") -> list[str]:
    """Split on separators that are not inside parentheses."""
    parts, depth, cur = [], 0, []
    for ch in text:
        depth += ch == "("
        depth -= ch == ")" and depth > 0
        if ch in seps and depth == 0:
            parts.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    parts.append("".join(cur))
    return parts


def _clean_item(s: str) -> str:
    return clean_spaces(s).strip(" .:;-–")


def _unique(items: list[str]) -> list[str]:
    seen: OrderedDict[str, str] = OrderedDict()
    for it in items:
        seen.setdefault(it.lower(), it)
    return list(seen.values())


_ENGLISH_LABEL = re.compile(r"\benglish\s+name\s*:\s*", re.I)
_LANG_TAG = re.compile(r"\(\s*(e|english)\s*\)\.?", re.I)


def parse_bangla_names(text: str | float) -> tuple[list[str], list[str]]:
    """Split MPBD `bangla_name` into (Bangla names, tribal-language names `Name (Tribe)`).
    Use `parse_bangla_cell` to also get English names and truncated names."""
    bangla, tribal, _, _ = parse_bangla_cell(text)
    return bangla, tribal


def parse_bangla_cell(text: str | float) -> tuple[list[str], list[str], list[str], list[str]]:
    """(Bangla names, tribal names, English names printed in the cell after 'English name:',
    names cut off by the 100-character cell limit: an unclosed '(' such as 'Khet paw(Muro')."""
    if not isinstance(text, str):
        return [], [], [], []
    english: list[str] = []
    parts = _ENGLISH_LABEL.split(text, maxsplit=1)
    if len(parts) == 2:
        text = parts[0]
        english = [x for x in (_clean_item(p) for p in split_top_level(parts[1])) if x]
    bangla, tribal, cut = [], [], []
    for raw in split_top_level(text):
        if raw.count("(") > raw.count(")"):
            cut.append(_clean_item(raw))
            continue
        tags = [t.strip(" .").lower() for t in _PAREN.findall(raw)]
        name = _clean_item(_PAREN.sub(" ", raw))
        if not name:
            continue
        tag_words = {w for t in tags for w in re.split(r"[\s,]+", t) if w}
        if tag_words & TRIBAL:
            tribal.append(f"{name} ({', '.join(t.title() for t in tags)})")
        else:
            bangla.append(name)  # untagged, "(B)"/"(Bangla)", or a Bangladeshi region
    return _unique(bangla), _unique(tribal), _unique(english), [c for c in cut if c]


def parse_list(text: str | float) -> list[str]:
    """Comma/semicolon list -> cleaned unique items ('-' and blanks dropped)."""
    if not isinstance(text, str):
        return []
    return _unique([x for x in (_clean_item(p) for p in split_top_level(text)) if x])


def parse_ailments(text: str | float, prose: str | float | None = None
                   ) -> tuple[list[str], bool]:
    """MPBD `disease` list -> (ailments, truncated). A cut-off last item is dropped.

    The CSV cuts cells at 255 and in some rows at 100 characters. A cell is cut if it is
    255 long, or if its last item is a strict prefix of a longer word in the row's
    `traditional_uses` prose ('antenata car' vs 'antenata care', 'aperie' vs 'aperient')."""
    if not isinstance(text, str):
        return [], False
    raw = text.strip().lstrip(":").strip()
    items = [x for x in (_clean_item(p) for p in split_top_level(raw)) if x]
    truncated = len(text) >= MAX_FIELD - 1 and not raw.endswith(".")
    if not truncated and items and not raw.endswith(".") and isinstance(prose, str):
        last = items[-1].lower()
        words = re.findall(r"[a-z]+", prose.lower())
        tail = last.split()[-1] if last.split() else ""
        whole = re.search(r"(?<![a-z])" + re.escape(last) + r"(?![a-z])", prose.lower())
        truncated = bool(tail) and not whole and any(
            w.startswith(tail) and w != tail for w in words)
    if truncated and items:
        items = items[:-1]
    return _unique(items), truncated


def resolve_species(name: str, synonyms: list[str],
                    lookup: dict[str, LabelEntry]) -> tuple[str, str]:
    """Return (canonical scientific name, how it matched: label_map | synonym | mpbd)."""
    key = species_key(name)
    if key in lookup:
        return lookup[key].scientific_name, "label_map"
    hits = {lookup[species_key(s)].scientific_name for s in synonyms if species_key(s) in lookup}
    if len(hits) == 1:
        return hits.pop(), "synonym"
    return canonical_genus_species(name), "mpbd"


def ingest_mpbd(cfg: KBConfig, registry: IdRegistry) -> tuple[list[Staged], dict[str, int]]:
    """Read the MPBD CSV and return staged Plant records plus summary counts."""
    df = pd.read_csv(cfg.source(SOURCE_ID).path, dtype=str)
    lookup = load_label_lookup(cfg.label_map)
    classes = set(load_classes(cfg.classes))
    groups: OrderedDict[str, list[tuple[pd.Series, str]]] = OrderedDict()
    for _, row in df.iterrows():
        synonyms = [clean_spaces(s) for s in str(row.get("synonyms") or "").split(";")
                    if s.strip() and s.strip() != "nan"]
        canonical, how = resolve_species(row["scientific_name"], synonyms, lookup)
        groups.setdefault(canonical, []).append((row, how))

    staged: list[Staged] = []
    stats = {"rows": len(df), "plants": 0, "merged_rows": 0, "truncated_ailments": 0,
             "tribal_names": 0, "label_map_matches": 0, "in_image_model": 0}
    for canonical, rows in groups.items():
        names_bn, names_en, tribal, families, uses, srcs, raws = [], [], [], [], [], [], []
        flags, synonyms, matched = [], [], {how for _, how in rows}
        for row, _ in rows:
            url = row["source_url"]
            ref = SourceRef(source_id=SOURCE_ID, page=None, raw_text_ref=url)
            srcs.append(ref)
            bn, tr, en_in_bn, cut_names = parse_bangla_cell(row.get("bangla_name"))
            names_bn += bn
            tribal += tr
            names_en += en_in_bn
            if cut_names:
                flags.append(f"bangla_name cut off ({url}): {cut_names} kept out of names")
            en = row.get("english_name")
            names_en += parse_list(_LANG_TAG.sub(" ", en) if isinstance(en, str) else en)
            if isinstance(row.get("family"), str):
                families.append(clean_spaces(row["family"]))
            ailments, cut = parse_ailments(row.get("disease"), row.get("traditional_uses"))
            if cut:
                flags.append(f"ailment list cut off ({url}); last item dropped")
            uses += [TraditionalUse(ailment=a, source=ref) for a in ailments]
            syn = row.get("synonyms")
            synonyms += [s for s in parse_list(syn.replace(";", ",") if isinstance(syn, str)
                                               else None)
                         if len(s.split()) >= 2]  # fragments of a cut cell are dropped
            raws.append({k: row[k] for k in ("scientific_name", "family", "bangla_name",
                                             "english_name", "description", "traditional_uses",
                                             "disease", "distribution_bd", "synonyms",
                                             "source_url") if isinstance(row.get(k), str)})
        if len(set(families)) > 1:
            flags.append(f"rows disagree on family: {sorted(set(families))}")
        seen_uses: set[tuple[str, str]] = set()
        uniq_uses = []
        for u in uses:
            k = (u.ailment.lower(), u.source.raw_text_ref)
            if k not in seen_uses:
                seen_uses.add(k)
                uniq_uses.append(u)
        plant = Plant(
            id=registry.get_or_create("plant", species_key(canonical)),
            scientific_name=canonical,
            family=max(families, key=families.count) if families else None,  # majority
            names_bangla=_unique(names_bn),
            names_english=_unique(names_en),
            found_in_bangladesh=True,
            traditional_uses_bd=uniq_uses,
            in_image_model=canonical in classes,
            sources=srcs,
        )
        staged.append(Staged("plant", plant, raws if len(raws) > 1 else raws[0],
                             aux={"mpbd_names": [r["scientific_name"] for r, _ in rows],
                                  "synonyms": _unique(synonyms),
                                  "tribal_names": _unique(tribal),
                                  "matched_via": sorted(matched)},
                             flags=flags))
        stats["plants"] += 1
        stats["merged_rows"] += len(rows) - 1
        stats["truncated_ailments"] += sum("ailment list cut off" in f for f in flags)
        stats["tribal_names"] += len(_unique(tribal))
        stats["label_map_matches"] += "mpbd" not in matched
        stats["in_image_model"] += plant.in_image_model
    return staged, stats


def main() -> None:
    """CLI: ingest MPBD and write `staging/MPBD.jsonl`."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="kb/config/sources.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    registry = IdRegistry(cfg.registry)
    staged, stats = ingest_mpbd(cfg, registry)
    out = cfg.processed_dir / "staging" / f"{SOURCE_ID}.jsonl"
    write_staged(out, staged)
    registry.save()
    print(f"{out}: {stats}")


if __name__ == "__main__":
    main()


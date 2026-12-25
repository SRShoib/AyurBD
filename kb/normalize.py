"""Normalize staged records across sources (PLAN task 12; user decisions of 2026-11-30).

1. Formulation name variants. Records already share an id when their `translit_key` is equal.
   Beyond that, *pure spelling variants* are linked automatically: same form suffix (Vati =
   Bati, Kwatha = Kwath, ...) and the same consonant skeleton of the name before the suffix
   (Chandramrut / Chandrmrut, Arogyvardhini / Arogyavardhini). Names that differ only in the
   suffix class (Arogyavardhini Rasa / Vati / Gutika) are NOT linked; they are listed for the
   researcher (`kb/reports/name_variants_suffix.csv`). Manual decisions live in
   `kb/config/aliases.yaml` (`merge`, `never_merge`).
2. Hazard flags carry across sources by formulation id: every hazard found in any record of
   a formulation (its own flags, its name and variants, its ingredient names, the scientific
   names of the plants its ingredients are linked to) is applied to all its records ("most
   cautious wins"). Caution also spreads to suffix variants (Arogyavardhini Rasa / Vati /
   bare 'Arogya bardhini'), whose ids and doses stay separate. Ingredient flags come from the
   ingredient's name.
3. Diseases: `red_flag` recomputed from `kb/safety/red_flags.yaml` on every name; GRAYU S2
   gives `mesh_id` when one of its labels is the disease's English name; a short GRAYU S1
   English description of the Ayurvedic name becomes a synonym.
4. Ingredients are linked to Plant records only through an explicit name: a printed
   scientific name (in brackets) matching a plant or a synonym, or a plant name that maps to
   exactly one plant; a metal or mineral name is never linked by name. Everything else stays
   unlinked (`kb/reports/unresolved_plants.csv`).
5. Diseases get Bangla search names from `kb/config/disease_names_bn.yaml` (drafted, to be
   reviewed by the researcher; search vocabulary only, not used for red flags).

Usage: python -m kb.normalize   (writes the review reports; `kb.build` uses `normalize`)
"""

from __future__ import annotations

import csv
import json
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from kb.compound_links import confirmed_pairs
from kb.config import KBConfig, load_config
from kb.safety.contents import mineral_text
from kb.safety.hazards import Hazard, find_hazards, load_hazards
from kb.safety.red_flags import load_red_flags, match_red_flags
from kb.schema import Disease, Formulation, Ingredient, Plant
from kb.staging import Staged, read_staged
from kb.textnorm import species_key, translit_key

SOURCES = ("BD_TG", "APB_BD_V4", "APB_BD_V5", "AYUSH_STG_2017", "AYUSH_STG_metabolic",
           "AYUSH_STG_dermatological", "KOSHA", "AFI", "MPBD")
ALIASES = Path(__file__).resolve().parent / "config" / "aliases.yaml"
DISEASE_NAMES_BN = Path(__file__).resolve().parent / "config" / "disease_names_bn.yaml"


def load_disease_names_bn(path: Path = DISEASE_NAMES_BN) -> dict[str, list[str]]:
    """Disease id -> Bangla search names (Bengali script, then romanised). Search vocabulary
    only (drafted for the researcher's review, `reviewed: false`); not used for red flags."""
    if not path.exists():
        return {}
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return {i: [*(v.get("bn") or []), *(v.get("bn_roman") or [])]
            for i, v in (data.get("names") or {}).items()}
HAZARD_FLAGS = ("toxic", "heavy_metal", "practitioner_only", "dose_dependent")

#: form suffix words -> class; spellings of one class count as the same suffix
SUFFIX_CLASSES: dict[str, str] = {}
for cls, words in {
    "vati": ["vati", "bati", "vatika", "batika", "tab", "tablet"],
    "gutika": ["gutika", "guti", "gutica"],
    "rasa": ["rasa", "ras"],
    "churna": ["churna", "choorna", "churnam", "curna", "chura"],
    "kwatha": ["kwatha", "kwath", "kvatha", "kvath", "kwat"],
    "kashaya": ["kashaya", "kashayam", "kasaya", "kashay"],
    "taila": ["taila", "tail", "tailam", "thailam", "tel", "oil"],
    "ghrita": ["ghrita", "ghritam", "ghrta", "ghreet"],
    "asava": ["asava", "asav", "asab", "ashob", "asob"],
    "arishta": ["arishta", "arista", "arisht", "arishtha", "arishtam", "arist", "rist"],
    "avaleha": ["avaleha", "avaleh", "abaleha", "abaleh", "leha", "lehya"],
    "guggulu": ["guggulu", "guggul", "gugulu"],
    "lauha": ["lauha", "loha", "louha", "lauh"],
    "bhasma": ["bhasma", "bhasm"],
    "mandura": ["mandura", "mandoor", "mandur", "manduram"],
    "pishti": ["pishti", "pisthi", "pishti"],
    "lepa": ["lepa", "lep", "lepam"],
    "malahara": ["malahara", "malahar", "malam"],
    "khanda": ["khanda", "khand", "paka"],
    "sindura": ["sindura", "sindur", "sindoora"],
}.items():
    for w in words:
        SUFFIX_CLASSES[w] = cls
_VOWELS = re.compile(r"[aeiouy]")
_DOUBLE = re.compile(r"(.)\1+")
_SCI = re.compile(r"\(\s*([A-Z][a-z]+)\s+([a-z][a-z-]+)")


# --- formulation name variants ----------------------------------------------------------

def name_parts(name: str) -> tuple[str, str | None]:
    """(core, suffix class): 'Arogya Vardhini Vati' -> ('arogyavardhini', 'vati')."""
    words = re.findall(r"[a-z]+", translit_key_words(name))
    if words and words[-1] in SUFFIX_CLASSES and len(words) > 1:
        return "".join(words[:-1]), SUFFIX_CLASSES[words[-1]]
    return "".join(words), None


def translit_key_words(name: str) -> str:
    """Lower-case letters and spaces only, diacritics removed (words kept apart)."""
    from kb.textnorm import strip_diacritics

    return re.sub(r"[^a-z ]+", " ", strip_diacritics(name).lower())


def skeleton(core: str) -> str:
    """Consonants of the translit key (sh->s, v->b, doubles collapsed by translit_key):
    the bucket in which spelling variants are looked for."""
    return _VOWELS.sub("", translit_key(core))


def romanisation_only(a: str, b: str) -> bool:
    """True if two translit keys differ only the way romanisations of one name differ: a vowel
    written as another vowel (Kalamegh / Kalomegh, Sanjivani / Sanjivini, Mrityunjaya /
    Mrutyunjaya) or an 'a' written or dropped (Chandramrut / Chandrmrut). Any consonant
    difference, or another vowel added or dropped (Rasona / Rasna), is a different name."""
    from difflib import SequenceMatcher

    for op, i1, i2, j1, j2 in SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        x, y = a[i1:i2], b[j1:j2]
        if op == "equal":
            continue
        if op == "replace" and len(x) == len(y) and all(c in "aeiouy" for c in x + y):
            continue
        if op in ("insert", "delete") and set(x + y) <= {"a"}:
            continue
        if op == "replace" and set(x + y) <= set("aeiouy") and len(x) != len(y):
            # e.g. 'ai' vs 'a': only an extra 'a' on one side is allowed
            if x.replace("a", "") == "" or y.replace("a", "") == "":
                continue
        return False
    return True


def spelling_variant(a: str, b: str) -> bool:
    """Pure spelling variants: same suffix class, at least 4 consonants, same first letter,
    and the names before the suffix differ only by romanisation (`romanisation_only`)."""
    (ca, sa), (cb, sb) = name_parts(a), name_parts(b)
    ka, kb_ = translit_key(ca), translit_key(cb)
    return (sa == sb and len(skeleton(ca)) >= 4 and ka[:1] == kb_[:1]
            and romanisation_only(ka, kb_))


def suffix_variant(a: str, b: str) -> bool:
    """Same name before the suffix (as for spelling variants) but a different suffix class,
    or a suffix on one side only ('Arogya bardhini' / 'Arogyavardhini Vati')."""
    (ca, sa), (cb, sb) = name_parts(a), name_parts(b)
    ka, kb_ = translit_key(ca), translit_key(cb)
    return (sa != sb and len(skeleton(ca)) >= 4 and ka[:1] == kb_[:1]
            and romanisation_only(ka, kb_))


def load_aliases(path: Path = ALIASES) -> dict[str, list[list[str]]]:
    """Manual decisions: `merge` = id groups to link, `never_merge` = id pairs to keep apart."""
    if not path.exists():
        return {"merge": [], "never_merge": []}
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return {"merge": data.get("merge") or [], "never_merge": data.get("never_merge") or []}


@dataclass
class VariantReport:
    """Linked spelling variants and suffix variants left for the researcher."""

    alias: dict[str, str] = field(default_factory=dict)  # id -> canonical id
    auto: list[tuple[str, str, str, str]] = field(default_factory=list)
    suffix: list[tuple[str, str, str, str]] = field(default_factory=list)


def link_variants(names: dict[str, set[str]], aliases: dict[str, list[list[str]]]
                  ) -> VariantReport:
    """Group formulation ids whose names are pure spelling variants (union-find; the lowest
    id is canonical); list suffix variants. `names` maps id -> all its printed names."""
    parent = {i: i for i in names}

    def root(i: str) -> str:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a: str, b: str) -> None:
        ra, rb = root(a), root(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    never = {frozenset(p) for p in aliases["never_merge"]}
    rep = VariantReport()
    by_skel: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for i, ns in names.items():  # ids in source order; names sorted (a set has no fixed order)
        for n in sorted(ns):
            by_skel[skeleton(name_parts(n)[0])].append((i, n))
    seen: set[tuple[str, str]] = set()
    for group in by_skel.values():
        for x in range(len(group)):
            for y in range(x + 1, len(group)):
                (ia, na), (ib, nb) = group[x], group[y]
                if ia == ib or (ia, ib) in seen or frozenset((ia, ib)) in never:
                    continue
                if spelling_variant(na, nb):
                    seen.add((ia, ib))
                    union(ia, ib)
                    rep.auto.append((ia, na, ib, nb))
                elif suffix_variant(na, nb):
                    seen.add((ia, ib))
                    rep.suffix.append((ia, na, ib, nb))
    for group in aliases["merge"]:
        for other in group[1:]:
            union(group[0], other)
    rep.alias = {i: root(i) for i in names if root(i) != i}
    return rep


# --- hazards -----------------------------------------------------------------------------

def record_hazards(f: Formulation, hazards: list[Hazard],
                   plant_names: dict[str, str] | None = None) -> set[str]:
    """Hazard ids of one record: its flags plus matches on its names, its ingredient names and
    the scientific names of the plants its ingredients are linked to."""
    ids = set(f.hazard_ids)
    linked = [(plant_names or {}).get(i.plant_id or "", "") for i in f.ingredients]
    for text in [f.name, *f.name_variants, *(i.raw_name for i in f.ingredients), *linked]:
        if text:
            ids |= {h.id for h in find_hazards(text, hazards)}
    return ids


def with_hazards(f: Formulation, ids: set[str], hazards: list[Hazard]) -> Formulation:
    """The record with the union of hazard ids and flags; ingredients flagged by name."""
    kind = {h.id: h.kind for h in hazards}
    data = f.model_dump()
    ings = []
    for ing in f.ingredients:
        ih = find_hazards(ing.raw_name, hazards)
        own = set(ing.hazard_ids) | {h.id for h in ih}
        ings.append(Ingredient.model_validate({
            **ing.model_dump(), "hazard_ids": sorted(own),
            **{k: any(kind.get(h) == k for h in own) for k in HAZARD_FLAGS}}))
        ids |= own
    data["ingredients"] = [i.model_dump() for i in ings]
    data["hazard_ids"] = sorted(ids)
    for k in HAZARD_FLAGS:
        data[k] = any(kind.get(h) == k for h in ids)
    return Formulation.model_validate(data)


# --- plants ------------------------------------------------------------------------------

def plant_index(plants: list[Staged]) -> tuple[dict[str, str], dict[str, set[str]]]:
    """(species key -> plant id, name key -> plant ids) from Plant records and their aux
    synonyms (MPBD scientific synonyms, MPBD names)."""
    sci: dict[str, str] = {}
    names: dict[str, set[str]] = defaultdict(set)
    for s in plants:
        p: Plant = s.record  # type: ignore[assignment]
        sci.setdefault(species_key(p.scientific_name), p.id)
        for syn in (s.aux or {}).get("synonyms", []) or []:
            sci.setdefault(species_key(syn), p.id)
        for n in [*p.names_bangla, *p.names_sanskrit, *p.names_english,
                  *((s.aux or {}).get("mpbd_names") or [])]:
            k = translit_key(n)
            if len(k) >= 3:
                names[k].add(p.id)
    return sci, names


_PART_WORDS = re.compile(r"\b(fruits?|roots?|leaf|leaves|seeds?|bark|whole plant|stems?|"
                         r"flowers?|rhizomes?|pulp|powder|shuddha|suddha)\b", re.I)


def link_ingredient(raw: str, sci: dict[str, str], names: dict[str, set[str]]
                    ) -> tuple[str | None, str]:
    """(plant id or None, how): printed scientific name first, then a unique name match.

    A metal or mineral name ('Loha', 'Vanga') is never matched to a plant by name: the same
    words are also plant synonyms. Only a printed scientific name links such a line."""
    m = _SCI.search(raw)
    if m:
        pid = sci.get(f"{m.group(1).lower()} {m.group(2).lower()}")
        if pid:
            return pid, "scientific name"
    if mineral_text(raw):
        return None, "mineral"
    base = re.sub(r"\(.*?\)", " ", raw)
    base = _PART_WORDS.sub(" ", base).split("-")[0]
    hits = names.get(translit_key(base), set())
    if len(hits) == 1:
        return next(iter(hits)), "name"
    return None, "ambiguous" if hits else "unresolved"


# --- diseases ----------------------------------------------------------------------------

def grayu_maps(path: Path) -> tuple[dict[str, list[str]], dict[str, list[tuple[str, str]]]]:
    """(S1 term key -> English descriptions, S2 term key -> [(label, mesh id)])."""
    s1: dict[str, list[str]] = defaultdict(list)
    s2: dict[str, list[tuple[str, str]]] = defaultdict(list)
    if not path.exists():
        return s1, s2
    for line in path.open(encoding="utf-8"):
        r = json.loads(line)
        for term in r.get("terms", []):
            if r["table"] == "S1" and r.get("description"):
                s1[translit_key(term)].append(r["description"])
            elif r["table"] == "S2":
                s2[translit_key(term)] += list(zip(r.get("labels", []), r.get("mesh_ids", []),
                                                   strict=False))
    return s1, s2


def normalize_disease(d: Disease, s1: dict[str, list[str]],
                      s2: dict[str, list[tuple[str, str]]], flags: Any) -> Disease:
    """Red flag from every name; GRAYU mesh_id and a short S1 synonym (copied text)."""
    data = d.model_dump()
    akey = translit_key(d.name_ayurvedic or "")
    ekey = translit_key(d.name_english)
    if not d.mesh_id:
        for label, mesh in s2.get(akey, []) + s2.get(ekey, []):
            if translit_key(label) == ekey:
                data["mesh_id"] = mesh
                break
    syn = list(d.synonyms)
    for desc in s1.get(akey, []):
        if len(desc.split()) <= 6 and desc not in syn and translit_key(desc) != ekey:
            syn.append(desc)
    data["synonyms"] = syn
    text = " ; ".join([d.name_english, d.name_ayurvedic or "", *syn])
    data["red_flag"] = d.red_flag or bool(match_red_flags(text, flags, disease=True))
    return Disease.model_validate(data)


# --- run ---------------------------------------------------------------------------------

@dataclass
class Normalized:
    """All staged records after normalization, plus review data."""

    staged: dict[str, list[Staged]]
    variants: VariantReport
    unresolved: list[tuple[str, str, str, str]]
    hazard_spread: list[tuple[str, str, str, list[str]]]


def load_staged(cfg: KBConfig) -> dict[str, list[Staged]]:
    """Staged records per source (sources without a staging file are skipped)."""
    folder = cfg.processed_dir / "staging"
    return {s: read_staged(folder / f"{s}.jsonl") for s in SOURCES
            if (folder / f"{s}.jsonl").exists()}


def normalize(cfg: KBConfig) -> Normalized:
    """Run steps 1-4 (module docstring) on all staged sources."""
    staged = load_staged(cfg)
    hazards, flags = load_hazards(), load_red_flags()
    forms = [(src, s) for src, items in staged.items() for s in items if s.kind == "formulation"]
    names: dict[str, set[str]] = defaultdict(set)
    for _, s in forms:
        names[s.record.id] |= {s.record.name, *s.record.name_variants}  # type: ignore[union-attr]
    variants = link_variants(names, load_aliases())

    def canon(i: str) -> str:
        return variants.alias.get(i, i)

    # ingredients -> plants first, so hazards can also be found through the linked plant
    plant_items = [s for items in staged.values() for s in items if s.kind == "plant"]
    sci, pnames = plant_index(plant_items)
    plant_sci = {s.record.id: s.record.scientific_name for s in plant_items}
    unresolved = []
    for src, s in forms:
        f0: Formulation = s.record  # type: ignore[assignment]
        ings = []
        for ing in f0.ingredients:
            pid, how = (ing.plant_id, "given") if ing.plant_id else \
                link_ingredient(ing.raw_name, sci, pnames)
            if pid is None:
                unresolved.append((src, f0.id, ing.raw_name, how))
            ings.append(ing.model_copy(update={"plant_id": pid}))
        s.record = f0.model_copy(update={"ingredients": ings})

    # caution groups: linked spelling variants and suffix variants (incl. a bare name) share
    # hazards ("most cautious wins"); ids and doses stay separate for suffix variants
    group: dict[str, str] = {}

    def gfind(i: str) -> str:
        while group.get(i, i) != i:
            i = group[i]
        return i

    for i in names:
        group.setdefault(canon(i), canon(i))
    # matches the researcher confirmed in compound_links.csv share hazards the same way
    links = confirmed_pairs()
    unknown = sorted({i for pair in links for i in pair if canon(i) not in group})
    if unknown:
        raise ValueError(f"compound_links.csv names unknown formulation ids: {unknown}")
    for ia, ib in [*((a, b) for a, _, b, _ in variants.suffix), *links]:
        ra, rb = gfind(canon(ia)), gfind(canon(ib))
        if ra != rb:
            group[max(ra, rb)] = min(ra, rb)
    found: dict[str, set[str]] = defaultdict(set)
    for _, s in forms:
        found[gfind(canon(s.record.id))] |= record_hazards(  # type: ignore[arg-type]
            s.record, hazards, plant_sci)
    spread = []
    s1, s2 = grayu_maps(cfg.processed_dir / "staging" / "GRAYU_terms.jsonl")
    bangla = load_disease_names_bn()
    for src, items in staged.items():
        for s in items:
            if s.kind == "formulation":
                f: Formulation = s.record  # type: ignore[assignment]
                cid = canon(f.id)
                before = set(f.hazard_ids)
                f = with_hazards(f, set(found[gfind(cid)]), hazards)
                if set(f.hazard_ids) - before:
                    spread.append((cid, f.name, src, sorted(set(f.hazard_ids) - before)))
                data = f.model_dump()
                data["id"] = cid
                s.record = Formulation.model_validate(data)
            elif s.kind == "disease":
                d = normalize_disease(s.record, s1, s2, flags)  # type: ignore[arg-type]
                extra = [n for n in bangla.get(d.id, []) if n not in d.names_bangla]
                s.record = d.model_copy(update={"names_bangla": [*d.names_bangla, *extra]})
    return Normalized(staged, variants, unresolved, spread)


def write_reports(cfg: KBConfig, n: Normalized) -> dict[str, Path]:
    """Review files for the researcher."""
    rep = cfg.reports_dir
    srcs: dict[str, set[str]] = defaultdict(set)
    for src, items in n.staged.items():
        for s in items:
            if s.kind == "formulation":
                srcs[s.record.id].add(src)
    for i, c in n.variants.alias.items():
        srcs[c] |= srcs.get(i, set())
    files = {}

    def write(name: str, header: list[str], rows: list[Any]) -> None:
        path = rep / name
        with path.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(header)
            w.writerows(rows)
        files[name] = path

    write("name_variants_auto.csv", ["id_a", "name_a", "id_b", "name_b", "linked_to"],
          [(a, na, b, nb, n.variants.alias.get(b, n.variants.alias.get(a, a)))
           for a, na, b, nb in sorted(n.variants.auto)])
    write("name_variants_suffix.csv",
          ["id_a", "name_a", "sources_a", "id_b", "name_b", "sources_b", "decision"],
          [(a, na, ";".join(sorted(srcs.get(n.variants.alias.get(a, a), set()))), b, nb,
            ";".join(sorted(srcs.get(n.variants.alias.get(b, b), set()))), "")
           for a, na, b, nb in sorted(n.variants.suffix)])
    write("unresolved_plants.csv", ["source", "formulation_id", "ingredient", "reason"],
          sorted(set(n.unresolved)))
    write("hazard_propagation.csv", ["formulation_id", "name", "source", "hazards_added"],
          [(c, name, src, ";".join(h)) for c, name, src, h in n.hazard_spread])
    return files


def main() -> None:
    """CLI: normalize and write the review reports."""
    cfg = load_config()
    n = normalize(cfg)
    files = write_reports(cfg, n)
    print(json.dumps({"auto_linked_pairs": len(n.variants.auto),
                      "ids_linked": len(n.variants.alias),
                      "suffix_variant_pairs": len(n.variants.suffix),
                      "unresolved_ingredients": len(set(n.unresolved)),
                      "hazard_spread_records": len(n.hazard_spread),
                      "reports": [str(p) for p in files.values()]}, indent=1))


if __name__ == "__main__":
    main()

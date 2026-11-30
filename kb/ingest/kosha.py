"""KOSHA (Bhaishajya Kalpana Kosha JSON, 176 entries) -> Formulation records.

Copy-only. KOSHA has no page numbers: every fact cites `KOSHA` with `page=None` and
`raw_text_ref="KOSHA#<entry index>"`. Indian source: `in_bd_official` is always False.
- `ingredients` is a comma list, a list ending in phrases ("and other herbs"), or prose
  ("A fine ash prepared from ..."); see `parse_ingredients`. Non-list cases are flagged.
- `indications` is free text; its items go to `aux.indications_raw` and are linked to
  Disease ids in normalize.
- Identical duplicate entries are dropped; same-name entries that differ are flagged.

Usage: python -m kb.ingest.kosha [--config kb/config/sources.yaml]
"""

from __future__ import annotations

import argparse
import json
import re
from typing import Any

from kb.config import KBConfig, load_config
from kb.ingest.mpbd import split_top_level
from kb.registry import IdRegistry
from kb.safety.hazards import find_hazards, load_hazards
from kb.schema import Formulation, FormulationType, Ingredient, SourcedText, SourceRef
from kb.staging import Staged, write_staged
from kb.textnorm import clean_spaces, translit_key

SOURCE_ID = "KOSHA"
MAX_LIST_ITEM_WORDS = 6
# Lowercase function words that mark a sentence rather than an ingredient name.
_PROSE_WORDS = frozenset("a an the with of as in is are and or combined made processed other "
                         "many often for to its version main combining containing like used "
                         "form decoction highly nourishing bitter herbs classical disorders "
                         "such group large number".split())
_LEADING_AND = re.compile(r"^and\s+", re.I)
# the LAST "of/with/including/like/containing" introduces the name ("processed with a large
# number of herbs including Jivanti" -> "Jivanti")
_TAIL_NAME = re.compile(r".*\b(?:of|with|including|like|containing)\s+(\S.*)$", re.I)
# a tail that is a whole formulation ("A decoction form of Guggulutiktakam Ghritam") is the
# parent preparation, not an ingredient
_FORM_OF = re.compile(r"\bform\s+of\s+\S", re.I)
_FORMULATION_WORD = re.compile(r"\b(ghrita|ghritam|taila|thailam|tailam|kashaya|kashayam|kwatha|"
                               r"churna|vati|gutika|avaleha|arishta|asava|bhasma)$", re.I)
_EMPTY = {"n/a", "na", "nil", "-", "none"}
_QTY = re.compile(r"^(?P<name>.+?)\s+in\s+(?P<qty>equal (?:parts|quantity|quantities))$", re.I)


def formulation_type(kosha_type: str, name: str) -> FormulationType:
    """Map a KOSHA type label (and, for mixed labels, the name) to a FormulationType."""
    key = translit_key(name)
    t = kosha_type.lower()
    if t.startswith("asava/arishta"):
        return FormulationType.arishta if "arist" in key else FormulationType.asava
    if t.startswith("bhasma/pishti"):
        return FormulationType.other if "pisti" in key else FormulationType.bhasma
    table = {"churna": "churna", "vati/gutika": "vati", "kwatha/kashayam": "kvatha",
             "taila": "taila", "ghrita": "ghrita", "avaleha/leha": "avaleha"}
    return FormulationType(table.get(t, "other"))


def _strip(s: str) -> str:
    return clean_spaces(s).strip(" .;")


def _is_ingredient_name(item: str) -> bool:
    m = _QTY.match(item)
    words = re.sub(r"\([^)]*\)", " ", m["name"] if m else item).split()
    return (0 < len(words) <= MAX_LIST_ITEM_WORDS
            and not any(w.lower() in _PROSE_WORDS for w in words))


def _tail_names(item: str) -> list[str]:
    """Names introduced at the end of a prose item, split on ' and '."""
    m = _TAIL_NAME.match(item)
    if not m or _FORM_OF.search(item[: m.start(1)] + m[1][:1]):
        return []
    out = []
    for part in re.split(r"\s+and\s+", m[1]):
        part = _strip(part)
        if _is_ingredient_name(part) and not _FORMULATION_WORD.search(part):
            out.append(part)
    return out


def parse_ingredients(text: str, main: list[str]) -> tuple[list[Ingredient], str, list[str]]:
    """Parse KOSHA `ingredients` text.

    Returns (ingredients, mode, non-name items). `mode` is `list` (every item is a name),
    `partial` (names plus at most two trailing phrases such as "and other herbs" or
    "processed with Eranda Taila", which are returned separately), or `main` (prose: the
    structured `main_ingredients` list is used instead).
    """
    items = [_strip(p) for p in split_top_level(text.strip().rstrip("."), ",")]
    items = [_LEADING_AND.sub("", it) for it in items if it]
    names, others = [], []
    for it in items:
        if _is_ingredient_name(it):
            names.append(it)
            continue
        others.append(it)
        names += _tail_names(it)  # "A fermented decoction of Arjuna bark" -> "Arjuna bark"
    main_names = [_strip(m) for m in main if _strip(m)]
    main_keys = {translit_key(re.sub(r"\(.*?\)", " ", m)) for m in main_names}

    def key(n: str) -> str:
        m = _QTY.match(n)
        return translit_key(re.sub(r"\(.*?\)", " ", m["name"] if m else n))

    overlap = any(key(n) in main_keys for n in names)
    if len(names) >= 2 and len(others) <= 2 and (overlap or not main_keys):
        out = []
        for it in names:
            m = _QTY.match(it)
            out.append(Ingredient(raw_name=m["name"], quantity=m["qty"]) if m
                       else Ingredient(raw_name=it))
        # names the source's own main_ingredients list gives but the text parse missed
        have = {key(n) for n in names}
        out += [Ingredient(raw_name=m) for m in main_names
                if not any(translit_key(re.sub(r"\(.*?\)", " ", m)) in h
                           or h in translit_key(re.sub(r"\(.*?\)", " ", m)) for h in have)]
        return out, ("partial" if others else "list"), others
    return [Ingredient(raw_name=m) for m in main_names], "main", items


def split_indications(text: str) -> list[str]:
    """Split the indications text into items on top-level commas and sentence ends."""
    parts = []
    for sentence in re.split(r"(?<=[.;])\s+", text.strip()):
        parts += [_strip(p) for p in split_top_level(sentence, ",;")]
    return [p for p in parts if p]


def build_record(i: int, e: dict[str, Any], registry: IdRegistry) -> Staged:
    """One KOSHA entry -> a staged Formulation."""
    ref = SourceRef(source_id=SOURCE_ID, page=None, raw_text_ref=f"KOSHA#{i}")
    ingredients, mode, others = parse_ingredients(e["ingredients"],
                                                  e.get("main_ingredients", []))
    name = _strip(e["name"])

    def sourced(field: str) -> list[SourcedText]:
        text = _strip(e.get(field) or "")
        if text.lower() in _EMPTY:  # "N/A" is a placeholder, not a dose or anupana
            return []
        return ([SourcedText(text=text, source_id=SOURCE_ID, page=None, ref=f"KOSHA#{i}")]
                if text else [])

    hazards = load_hazards()
    kinds = ("toxic", "heavy_metal", "practitioner_only", "dose_dependent")
    flagged = []
    for ing in ingredients:
        ih = find_hazards(ing.raw_name, hazards)
        flagged.append(ing.model_copy(update={
            "hazard_ids": sorted({h.id for h in ih}),
            **{k: any(h.kind == k for h in ih) for k in kinds}}))
    # also the raw ingredient text (names a prose fallback dropped), the name, dose, anupana
    scan = [name, e.get("ingredients") or "", *(e.get("main_ingredients") or []),
            e.get("dosage") or "", e.get("anupana") or ""]
    hz = {h.id: h for t in scan for h in find_hazards(t, hazards)}
    hz |= {h: next(x for x in hazards if x.id == h) for i in flagged for h in i.hazard_ids}
    rec = Formulation(
        id=registry.get_or_create("formulation", translit_key(name)),
        name=name,
        type=formulation_type(e["type"], name),
        ingredients=flagged,
        dose=sourced("dosage"),
        anupana=sourced("anupana"),
        in_bd_official=False,
        sources=[ref],
        hazard_ids=sorted(hz),
        **{k: any(h.kind == k for h in hz.values()) for k in kinds},
    )
    flags = {"list": [], "partial": ["ingredient list is partial; extra phrases in aux"],
             "main": ["ingredients given as prose; main_ingredients list used"]}[mode]
    aux = {"category": e.get("category"), "reference": e.get("reference"),
           "indications_raw": split_indications(e.get("indications", "")),
           "main_ingredients": e.get("main_ingredients", []),
           "ingredients_mode": mode, "ingredients_other": others}
    return Staged("formulation", rec, raw_text=e, aux=aux, flags=flags)


def ingest_kosha(cfg: KBConfig, registry: IdRegistry) -> tuple[list[Staged], dict[str, int]]:
    """Read the KOSHA JSON and return staged Formulation records plus summary counts."""
    entries = json.loads(cfg.source(SOURCE_ID).path.read_text(encoding="utf-8"))
    staged: list[Staged] = []
    seen: dict[str, tuple[int, dict[str, Any]]] = {}
    stats = {"entries": len(entries), "formulations": 0, "identical_duplicates": 0,
             "conflicting_duplicates": 0, "ingredients_list": 0, "ingredients_partial": 0,
             "ingredients_main": 0}
    for i, e in enumerate(entries):
        key = translit_key(e["name"])
        if key in seen:
            j, first = seen[key]
            if first == e:
                stats["identical_duplicates"] += 1
                continue
            stats["conflicting_duplicates"] += 1
            prev = next(s for s in staged if s.raw_text is first)
            prev.flags.append(f"KOSHA#{i} has the same name with different content; not merged")
            continue
        seen[key] = (i, e)
        st = build_record(i, e, registry)
        stats[f"ingredients_{st.aux['ingredients_mode']}"] += 1
        staged.append(st)
    stats["formulations"] = len(staged)
    return staged, stats


def main() -> None:
    """CLI: ingest KOSHA and write `staging/KOSHA.jsonl`."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="kb/config/sources.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    registry = IdRegistry(cfg.registry)
    staged, stats = ingest_kosha(cfg, registry)
    out = cfg.processed_dir / "staging" / f"{SOURCE_ID}.jsonl"
    write_staged(out, staged)
    registry.save()
    print(f"{out}: {stats}")


if __name__ == "__main__":
    main()

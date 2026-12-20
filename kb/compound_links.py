"""Likely matches for compound preparations whose contents are unknown, for the researcher.

A Bangladeshi compound preparation (ras, loha, bati, guggulu ...) with no ingredient list and no
hazard flag cannot be checked, so its dose is hidden. This tool proposes, by spelling and
transliteration only, which known records (with ingredients or hazard flags) may be the same
preparation. Nothing is applied until the researcher writes `yes` in the `same` column of
`kb/config/compound_links.csv`:

- a `yes` row makes the two records share their hazard flags (`kb.normalize`);
- the dose is shown again only if every name of the record has a `yes` match whose ingredient
  list is complete (a toxic or heavy-metal flag still hides it).

Run: `python -m kb.compound_links` (keeps the answers already written), then, after marking,
`python -m kb.build`.
"""

from __future__ import annotations

import csv
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path

from kb.safety.contents import is_mineral, single_plants
from kb.safety.dose_display import composition_unknown
from kb.schema import Formulation
from kb.store import KnowledgeBase, load_kb
from kb.textnorm import strip_diacritics, translit_key

LINKS = Path(__file__).resolve().parent / "config" / "compound_links.csv"
REPORT = Path("kb/reports/compound_links.md")
STAGING = Path("data/processed/kb/staging")
UNKNOWN_REPORT = Path("kb/reports/unknown_composition_shown.md")
FIELDS = ("bd_id", "bd_name", "part", "candidate_id", "candidate_name", "candidate_sources",
          "similarity", "note", "candidate_hazards", "ingredient_list", "same")
MIN_SIMILARITY = 0.75
TOP = 3
_PARTIAL_FLAGS = ("ingredient list is partial", "ingredients given as prose")
_DROP = re.compile(r"(?<![a-z])(tab|tah|specially in pregnancy|\d+ ?mg)(?![a-z])\.?")
_BRIHAT = re.compile(r"(?<![a-z])(br|brh)(?![a-z])\.?")
_BRACKET = re.compile(r"\(([^)]*)\)")
_BINOMIAL = re.compile(r"\([A-Z][a-z]+ [A-Za-z]")  # a single-herb entry: 'X (Genus species)'
_QUALIFIERS = ("brihat", "maha", "lagu", "swalp")  # 'maha yogaraj' is not 'yogaraj'
_OIL = re.compile(r"taila|tail\b|\boil\b", re.I)
_CLASS = {"ras": "ras", "bati": "pill", "batik": "pill", "gurik": "pill", "gutik": "pill",
          "guti": "pill", "lo": "loha", "loh": "loha", "lob": "loha", "basm": "bhasma",
          "gugul": "guggulu", "gugulu": "guggulu", "sindur": "sindura", "parpati": "parpati",
          "curn": "churna", "taila": "oil", "tail": "oil", "grita": "ghrita", "arista": "arishta",
          "asav": "asava", "kvata": "kwatha", "avaleh": "avaleha"}


@dataclass(frozen=True)
class Name:
    """One name of a preparation, folded for comparison."""

    text: str
    core: str
    form: str | None


def _fold(word: str) -> str:
    """The transliteration key of one word, with the extra Bangla spellings (o for a, j for y)."""
    return translit_key(word).replace("o", "a").replace("y", "j")


_FORM = {_fold(k) if k not in ("lo", "lob") else k.replace("o", "a"): v for k, v in _CLASS.items()}


_FORM_WORDS = {k.replace("a", "o") for k in _FORM}


def fold_name(text: str) -> Name:
    """Split a name into its folded core and its form word ('Jogendro ros' -> yagendra + ras)."""
    words = [w for w in (_fold(x) for x in re.findall(r"[a-z]+", strip_diacritics(text).lower()))
             if w]
    form = None
    if len(words) > 1 and words[-1] in _FORM:
        form = _FORM[words.pop()]
    elif len(words) == 1:  # 'Khudhabati'
        for key, value in _FORM.items():
            if len(key) >= 3 and words[0].endswith(key) and len(words[0]) > len(key) + 3:
                words, form = [words[0][: -len(key)]], value
                break
    return Name(text, "".join(words), form)


def name_parts(name: str) -> list[str]:
    """The alternative names a printed name holds ('A ras/ B louha', 'A vati (B gurika)'). A part
    that is only a form word takes the name before it ('A louha/ras' -> 'a louha', 'a ras')."""
    s = _BRIHAT.sub("brihat", _DROP.sub(" ", strip_diacritics(name).lower()))
    inside = [m for m in _BRACKET.findall(s) if fold_name(m).form]  # else a qualifier: (atisar)
    s = _BRACKET.sub(" ", s)
    parts = [" ".join(re.sub(r"[^a-z ]", " ", p).split()) for p in [*s.split("/"), *inside]]
    out: list[str] = []
    stem: list[str] = []
    for part in (p for p in parts if p):
        words = part.split()
        if len(words) == 1 and _fold(words[0]).replace("a", "o") in _FORM_WORDS and stem:
            words = [*stem, words[0]]
        else:
            last_is_form = len(words) > 1 and _fold(words[-1]) in _FORM
            stem = words[:-1] if last_is_form else words
        out.append(" ".join(words))
    return list(dict.fromkeys(out))


def _qualifier(core: str) -> str | None:
    return next((q for q in _QUALIFIERS if core.startswith(q)), None)


def is_herb(f: Formulation) -> bool:
    """A record of one plant, however many spellings its ingredient list has."""
    distinct = {i.plant_id or translit_key(i.raw_name) for i in f.ingredients}
    return bool(_BINOMIAL.search(f.name)) or len(distinct) == 1


def similarity(a: Name, b: Name) -> tuple[float, str] | None:
    """(score, note) of two folded names, or None if they cannot be the same preparation."""
    if not a.core or not b.core or _qualifier(a.core) != _qualifier(b.core):
        return None
    note = ""
    vowels = set("aeiou")
    if a.core[0] != b.core[0] and not {a.core[0], b.core[0]} <= vowels:
        return None
    if a.form and b.form and a.form != b.form:
        if {a.form, b.form} != {"ras", "pill"}:
            return None
        note = "one is called ras, the other vati/bati"
    elif a.form != b.form:
        note = "form word on one side only"
    score = SequenceMatcher(None, a.core, b.core, autojunk=False).ratio()
    if score < MIN_SIMILARITY or (min(len(a.core), len(b.core)) <= 4 and a.core != b.core):
        return None
    return score, note


def partial_refs(staging: Path = STAGING) -> frozenset[str]:
    """`raw_text_ref` of the staged records whose ingredient list the parser marked incomplete."""
    refs: set[str] = set()
    for path in sorted(staging.glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if any(f.startswith(_PARTIAL_FLAGS) for f in row.get("flags", [])):
                refs |= {s["raw_text_ref"] for s in row["record"].get("sources", [])}
    return frozenset(refs)


def ingredient_list(f: Formulation, partial: frozenset[str]) -> str:
    """'complete', 'partial' or 'none'."""
    if not f.ingredients:
        return "none"
    return "partial" if any(s.raw_text_ref in partial for s in f.sources) else "complete"


def is_hidden(f: Formulation, singles: frozenset[tuple[str, str]]) -> bool:
    """A preparation with a dose that is hidden because no source used lists its
    ingredients (and not already by a toxic, heavy-metal or practitioner-only flag)."""
    return (bool(f.dose) and not f.ingredients
            and not (f.toxic or f.heavy_metal or f.practitioner_only)
            and ((f.id, f.name) not in singles
                 or any(composition_unknown(n, has_ingredients=False, form=f.type.value)
                        for n in [f.name, *f.name_variants])))


def shown_without_ingredients(kb: KnowledgeBase, singles: frozenset[tuple[str, str]]
                              ) -> list[Formulation]:
    """Records of any source with no ingredient list whose dose is still shown."""
    return [f for f in kb.formulations.values()
            if f.dose and not f.ingredients and not is_hidden(f, singles)
            and not (f.toxic or f.heavy_metal or f.practitioner_only)
            and not is_mineral(f, ingredients_complete=False)]


def propose(kb: KnowledgeBase, partial: frozenset[str]) -> list[dict[str, str]]:
    """One row per (hidden Bangladeshi record, name part, candidate); a part without candidate
    gets an empty row, so that it is seen and counts as unconfirmed. Indian-only records are
    hidden too but get no matches proposed."""
    known = [f for f in kb.formulations.values() if f.ingredients or f.hazard_ids]
    folded = {f.id: [fold_name(p) for n in [f.name, *f.name_variants] for p in name_parts(n)]
              for f in known}
    rows = []
    singles = single_plants()
    for f in (x for x in kb.formulations.values()
              if x.in_bd_official and is_hidden(x, singles)):
        for part in name_parts(f.name):
            mine = fold_name(part)
            hits = []
            for c in known:
                scores = [s for other in folded[c.id]
                          if (s := similarity(mine, other))
                          and not (not other.form and is_herb(c))]
                if scores and c.id != f.id and not (_OIL.search(c.name) and not _OIL.search(part)):
                    score, note = max(scores)
                    hits.append((-score, bool(note), not c.hazard_ids, c.id, c, note))
            base = {"bd_id": f.id, "bd_name": f.name, "part": part}
            for neg, *_, c, note in sorted(hits, key=lambda h: h[:4])[:TOP]:
                rows.append(base | {
                    "candidate_id": c.id, "candidate_name": c.name,
                    "candidate_sources": ", ".join(dict.fromkeys(s.source_id for s in c.sources)),
                    "similarity": f"{-neg:.2f}", "note": note,
                    "candidate_hazards": ", ".join(c.hazard_ids),
                    "ingredient_list": ingredient_list(c, partial), "same": ""})
            if not hits:
                rows.append(base | dict.fromkeys(FIELDS[3:], ""))
    return rows


def read_links(path: Path = LINKS) -> list[dict[str, str]]:
    """The CSV rows; `same` must be yes, no or empty."""
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    for row in rows:
        row["same"] = (row.get("same") or "").strip().lower()
        if row["same"] not in ("", "yes", "no"):
            raise ValueError(f"{path.name}: `same` must be yes, no or empty, "
                             f"not {row['same']!r} ({row['bd_id']})")
    return rows


def confirmed_pairs(path: Path = LINKS) -> list[tuple[str, str]]:
    """(hidden record id, matched record id) for every `yes` row."""
    return [(r["bd_id"], r["candidate_id"]) for r in read_links(path)
            if r["same"] == "yes" and r["candidate_id"]]


@dataclass(frozen=True)
class Verified:
    """What the answers say about each record's contents."""

    linked: frozenset[str]  # at least one `yes`
    complete: frozenset[str]  # every name part has a `yes` with a complete ingredient list
    hazards: dict[str, frozenset[str]]  # hazard ids of the matched records
    mineral: frozenset[str]  # matched to a metal or mineral preparation


def verified(formulations: Mapping[str, Formulation], path: Path = LINKS,
             staging: Path = STAGING) -> Verified:
    """Records the researcher has matched, and those whose whole composition is thereby known.

    Only the ids and the `yes` come from the CSV. The names that must be matched, the matched
    records' ingredient lists and their hazards are read from the KB, so a deleted, stale or
    hand-edited row cannot make a preparation look complete. A row whose record names differ
    from the KB's (ids renumbered by a rebuild) still shares hazards but completes nothing.
    Without the staging files the ingredient lists cannot be judged, and nothing is complete."""
    yes: dict[str, dict[str, set[str]]] = {}
    stale: set[str] = set()
    for r in read_links(path):
        if r["same"] == "yes" and r["candidate_id"]:
            yes.setdefault(r["bd_id"], {}).setdefault(r["part"], set()).add(r["candidate_id"])
            for key, name in (("bd_id", "bd_name"), ("candidate_id", "candidate_name")):
                record = formulations.get(r[key])
                if record is None or record.name != r.get(name):
                    stale.add(r["bd_id"])
    partial = partial_refs(staging) if any(staging.glob("*.jsonl")) else None
    complete, hazards, mineral = set(), {}, set()
    for bd_id, parts in yes.items():
        matched = [formulations[c] for ids in parts.values() for c in ids if c in formulations]
        hazards[bd_id] = frozenset(h for c in matched for h in c.hazard_ids)
        if any(is_mineral(c, ingredients_complete=partial is not None
                          and ingredient_list(c, partial) == "complete") for c in matched):
            mineral.add(bd_id)
        record = formulations.get(bd_id)
        if record is None or partial is None or bd_id in stale:
            continue
        if all(any(c in formulations and ingredient_list(formulations[c], partial) == "complete"
                   for c in parts.get(part, ()))
               for part in name_parts(record.name)):
            complete.add(bd_id)
    return Verified(frozenset(yes), frozenset(complete), hazards, frozenset(mineral))


def report(rows: list[dict[str, str]]) -> str:
    """The table to read; the answers go into the CSV."""
    hidden = {r["bd_id"] for r in rows}
    with_candidate = {r["bd_id"] for r in rows if r["candidate_id"]}
    lines = [
        "# Hidden compound doses: likely matches", "",
        f"{len(hidden)} Bangladeshi compound preparations have their dose hidden because their "
        f"contents are unknown; {len(with_candidate)} have at least one candidate below.",
        "",
        "Write `yes` or `no` in the `same` column of `kb/config/compound_links.csv`. A match is "
        "proposed from spelling alone: it may be a different preparation. `yes` shares the "
        "hazard flags; the dose is shown again only when every name in the row group has a `yes` "
        "with a complete ingredient list and no toxic or heavy-metal flag.", "",
        "| # | Bangladeshi record | name part | candidate | similarity | candidate hazards | "
        "ingredient list | note |", "|---|---|---|---|---|---|---|---|"]
    for n, r in enumerate((r for r in rows if r["candidate_id"]), 1):
        lines.append(
            f"| {n} | {r['bd_id']} {r['bd_name']} | {r['part']} | {r['candidate_id']} "
            f"{r['candidate_name']} ({r['candidate_sources']}) | {r['similarity']} | "
            f"{r['candidate_hazards'] or '-'} | {r['ingredient_list']} | {r['note'] or '-'} |")
    lines += ["", "## Names with no candidate (dose stays hidden)", ""]
    lines += [f"- {r['bd_id']} {r['bd_name']}: {r['part']}" for r in rows if not r["candidate_id"]]
    return "\n".join(lines).replace("*", "\\*") + "\n"


def unknown_report(records: list[Formulation]) -> str:
    """The list of records whose dose still shows although no ingredient list was found."""
    lines = [
        "# Doses shown although the record has no ingredient list", "",
        f"{len(records)} records, all sorted as a single plant in "
        "`kb/config/composition_sort.csv`. Every other record without an ingredient list, from "
        "any source, has its dose hidden.", "",
        "| record | form | name |", "|---|---|---|"]
    lines += [f"| {f.id} | {f.type.value} | {f.name} |"
              for f in sorted(records, key=lambda f: (f.type.value, f.id))]
    return "\n".join(lines).replace("*", "\\*") + "\n"


def main() -> None:
    """Write the CSV (keeping earlier answers) and the two tables."""
    kb = load_kb()
    old = read_links()
    before = {(r["bd_id"], r["part"], r["candidate_id"]): r["same"] for r in old}
    rows = propose(kb, partial_refs())
    keys = set()
    for r in rows:
        key = (r["bd_id"], r["part"], r["candidate_id"])
        keys.add(key)
        r["same"] = before.get(key, "")
    # an answered record drops out of the proposals once applied: keep all of its rows
    answered = {r["bd_id"] for r in old if r["same"]}
    rows += [r for r in old if r["bd_id"] in answered
             and (r["bd_id"], r["part"], r["candidate_id"]) not in keys]
    rows.sort(key=lambda r: (r["bd_id"], r["part"]))
    with LINKS.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    REPORT.write_text(report(rows), encoding="utf-8")
    shown = shown_without_ingredients(kb, single_plants())
    UNKNOWN_REPORT.write_text(unknown_report(shown), encoding="utf-8")
    found = sum(bool(r["candidate_id"]) for r in rows)
    print(f"{len({r['bd_id'] for r in rows})} records, {found} candidate rows -> "
          f"{LINKS.name}, {REPORT}; {len(shown)} still shown -> {UNKNOWN_REPORT}")


if __name__ == "__main__":
    main()

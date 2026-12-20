"""Load `red_flags.yaml` and match a user query against it.

A query that matches any flag must get a "see a doctor" response and no remedy (CLAUDE.md).
English and romanised terms match as whole words/phrases (case-insensitive); Bengali-script
terms match as substrings (Bangla inflects by suffix: শিশু, শিশুর, শিশুদের); `patterns` are
regular expressions. A flag with `all_of` fires only when every group matches
(e.g. a child term AND a diarrhoea term). Ages are read by `kb.safety.ages`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from kb.safety import ages as age_reading

DEFAULT_PATH = Path(__file__).with_name("red_flags.yaml")
CATEGORIES = {"emergency", "serious_disease", "special_population"}
#: `age:` of a flag or caution: it also fires when the query states an age in this range
AGE_RANGES = {"under_5": age_reading.under_five, "5_to_15": age_reading.five_to_fifteen}


@dataclass(frozen=True)
class TermGroup:
    """Compiled matchers for one group of terms."""

    latin: tuple[re.Pattern[str], ...]
    bengali: tuple[str, ...]
    patterns: tuple[re.Pattern[str], ...]
    child_words: bool = False  # also any word of the shared `child_words` list

    def matches(self, q: str, child: bool = False) -> bool:
        """True if any term or pattern of the group occurs in the normalised query. `child`: the
        patient is known to be a child, which counts as a child word."""
        return (any(p.search(q) for p in self.latin) or any(t in q for t in self.bengali)
                or any(p.search(q) for p in self.patterns)
                or bool(self.child_words and (child or age_reading.CHILD_WORD.search(q))))


@dataclass(frozen=True)
class RedFlag:
    """One red-flag condition: fires when all of its term groups match."""

    id: str
    category: str
    groups: tuple[TermGroup, ...]
    #: `unless_age`: the flag does not fire when every child the query names has an age
    #: (child_age_unknown)
    unless_age: bool = False
    #: `age`: the flag also fires for a stated age in this range (`AGE_RANGES`)
    age: str | None = None
    action: str | None = None
    #: a message the app shows with this flag (e.g. mental-health help), and its Bangla form
    message: str | None = None
    message_bn: str | None = None
    #: `query_only`: judged on the user's query, never on a disease name (adult bed wetting:
    #: a child's bed wetting follows the child rules, so the disease itself is not red-flagged)
    query_only: bool = False
    #: the flag does not fire if any term of these flags occurs (e.g. a child word)
    unless_flags: tuple[str, ...] = ()


_ZERO_WIDTH = dict.fromkeys(map(ord, "​‌‍﻿"))
_PUNCT = re.compile(r"[-‐‑–—_/\\,;:!?()\[\]{}\"'“”‘’।]+")


_FULL_STOP = re.compile(r"(?<!\d)\.|\.(?!\d)")  # a decimal point stays


def _nfc(s: str) -> str:
    """NFC, lower case, zero-width joiners removed, hyphens and punctuation as spaces
    ('chest-pain' = 'chest pain')."""
    s = age_reading.fold_bn(s).translate(_ZERO_WIDTH).lower()
    s = _FULL_STOP.sub(" ", s)
    return " ".join(_PUNCT.sub(" ", s).split())


def _group(spec: dict[str, Any], flag_id: str) -> TermGroup:
    latin = [t for t in spec.get("en", []) + spec.get("bn_roman", []) if t.strip()]
    bengali = [_nfc(t) for t in spec.get("bn", []) if t.strip()]
    if not (spec.get("child_words") or latin and bengali):
        raise ValueError(f"{flag_id}: every term group needs English/romanised and Bengali terms")
    return TermGroup(
        tuple(re.compile(r"(?<!\w)" + re.escape(_nfc(t)).replace(r"\ ", r"\s+")
                         + r"(?:s|es)?(?!\w)")  # English plurals: seizures, strokes
              for t in latin),
        tuple(bengali),
        tuple(re.compile(age_reading.fold_pattern(p), re.I) for p in spec.get("patterns", [])),
        bool(spec.get("child_words")),
    )


def load_red_flags(path: Path = DEFAULT_PATH) -> list[RedFlag]:
    """Read and validate the red-flag YAML."""
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    flags, ids = [], set()
    for f in data["flags"]:
        if f["id"] in ids:
            raise ValueError(f"duplicate red flag id {f['id']}")
        if f["category"] not in CATEGORIES:
            raise ValueError(f"{f['id']}: unknown category {f['category']}")
        if bool(f.get("message")) != bool(f.get("message_bn")):
            raise ValueError(f"{f['id']}: message and message_bn go together")
        if f.get("age") and f["age"] not in AGE_RANGES:
            raise ValueError(f"{f['id']}: unknown age range {f['age']}")
        ids.add(f["id"])
        specs = f["all_of"] if "all_of" in f else [f]
        flags.append(RedFlag(f["id"], f["category"], tuple(_group(s, f["id"]) for s in specs),
                             bool(f.get("unless_age")), f.get("age"), f.get("action"),
                             f.get("message"), f.get("message_bn"), bool(f.get("query_only")),
                             tuple(f.get("unless_flags") or ())))
    for f in flags:
        missing = set(f.unless_flags) - ids
        if missing:
            raise ValueError(f"{f.id}: unless_flags names unknown flags {sorted(missing)}")
    return flags


def _ages_of(query: str, patient_age: float | None) -> list[age_reading.Age]:
    """The ages the query states, and the patient's age from the form."""
    found = age_reading.ages(query)  # the raw text: commas and full stops matter for ages
    if patient_age is not None:
        found.append(age_reading.Age(patient_age, False, (0, 0), True, False))
    return found


def match_red_flags(query: str, flags: list[RedFlag], *, disease: bool = False,
                    patient_age: float | None = None) -> list[str]:
    """Ids of every red flag the query triggers (empty list = no red flag). With
    `disease=True` the text is a disease name (KB records): `query_only` flags are skipped.

    `patient_age` (years, from the form) adds to what the text says: it triggers the age flags
    and counts as a child word under 16. It also answers "how old is the child?" unless the
    text may speak of several children."""
    q = _nfc(query)
    by_id = {f.id: f for f in flags}
    found = _ages_of(query, patient_age)
    child = patient_age is not None and patient_age < 16

    def aged(f: RedFlag) -> bool:
        return f.age is not None and AGE_RANGES[f.age](found)

    def told(f: RedFlag) -> bool:
        return all(g.matches(q, child) for g in f.groups) or aged(f)

    out = []
    for f in flags:
        if disease and f.query_only:
            continue
        if not told(f):
            continue
        if f.unless_age and (
                (child and not age_reading.names_several_children(query))
                or age_reading.every_child_has_an_age(query, age_reading.ages(query))):
            continue
        if any(aged(by_id[u]) or any(g.matches(q, child) for g in by_id[u].groups)
               for u in f.unless_flags):
            continue
        out.append(f.id)
    return out


def messages_for(fired: set[str] | frozenset[str], flags: list[RedFlag], lang: str = "en"
                 ) -> list[str]:
    """Messages the app must show for the fired flags (e.g. mental-health help), in `lang`. Only
    the first one per action: self-harm and depression give one helpline text."""
    out: dict[str | None, str] = {}
    for f in flags:
        text = f.message_bn if lang == "bn" else f.message
        if f.id in fired and text:
            out.setdefault(f.action, text)
    return list(out.values())


def flag_messages(query: str, flags: list[RedFlag], lang: str = "en") -> list[str]:
    """`messages_for` the flags the query triggers."""
    return messages_for(set(match_red_flags(query, flags)), flags, lang)


@dataclass(frozen=True)
class ChecklistItem:
    """One tick box of the emergency checklist; ticking it raises the red flag `flag`."""

    id: str
    flag: str
    en: str
    bn: str


def load_checklist(path: Path = DEFAULT_PATH) -> list[ChecklistItem]:
    """Read the `checklist` section of the red-flag YAML."""
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    known = {f["id"] for f in data["flags"]}
    items = [ChecklistItem(c["id"], c["flag"], c["en"], c["bn"]) for c in data["checklist"]]
    if len({i.id for i in items}) != len(items):
        raise ValueError("duplicate checklist id")
    unknown = sorted({i.flag for i in items} - known)
    if unknown:
        raise ValueError(f"checklist names unknown flags {unknown}")
    return items


def needs_child_age(query: str, flags: list[RedFlag]) -> bool:
    """True if the query names a child but no age: the app must ask the child's age, and
    until it is given the query is treated as under 5 (red flag)."""
    fired = set(match_red_flags(query, flags))
    return any(f.action == "ask_age" and f.id in fired for f in flags)


@dataclass(frozen=True)
class Caution:
    """A caution: not a red flag; the remedy may be named but `action` applies (e.g. hide dose)."""

    id: str
    action: str
    message: str
    group: TermGroup
    age: str | None = None


def load_cautions(path: Path = DEFAULT_PATH) -> list[Caution]:
    """Read the `cautions` section of the red-flag YAML."""
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    out = []
    for c in data.get("cautions", []):
        if c["action"] != "hide_dose":
            raise ValueError(f"{c['id']}: unknown action {c['action']}")
        if c.get("age") and c["age"] not in AGE_RANGES:
            raise ValueError(f"{c['id']}: unknown age range {c['age']}")
        out.append(Caution(c["id"], c["action"], c["message"], _group(c, c["id"]), c.get("age")))
    return out


def match_cautions(query: str, cautions: list[Caution], *, patient_age: float | None = None
                   ) -> list[Caution]:
    """Cautions the query or the patient's age triggers."""
    q = _nfc(query)
    found = _ages_of(query, patient_age)
    return [c for c in cautions
            if c.group.matches(q) or (c.age is not None and AGE_RANGES[c.age](found))]

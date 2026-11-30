"""Load `red_flags.yaml` and match a user query against it.

A query that matches any flag must get a "see a doctor" response and no remedy (CLAUDE.md).
English and romanised terms match as whole words/phrases (case-insensitive); Bengali-script
terms match as substrings (Bangla inflects by suffix: শিশু, শিশুর, শিশুদের); `patterns` are
regular expressions (ages). A flag with `all_of` fires only when every group matches
(e.g. a child term AND a diarrhoea term).
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

DEFAULT_PATH = Path(__file__).with_name("red_flags.yaml")
CATEGORIES = {"emergency", "serious_disease", "special_population"}


@dataclass(frozen=True)
class TermGroup:
    """Compiled matchers for one group of terms."""

    latin: tuple[re.Pattern[str], ...]
    bengali: tuple[str, ...]
    patterns: tuple[re.Pattern[str], ...]

    def matches(self, q: str) -> bool:
        """True if any term or pattern of the group occurs in the normalised query."""
        return (any(p.search(q) for p in self.latin) or any(t in q for t in self.bengali)
                or any(p.search(q) for p in self.patterns))


@dataclass(frozen=True)
class RedFlag:
    """One red-flag condition: fires when all of its term groups match."""

    id: str
    category: str
    groups: tuple[TermGroup, ...]
    #: `unless_age`: the flag fires only when the query states no age (child_age_unknown)
    unless_age: tuple[re.Pattern[str], ...] = ()
    action: str | None = None
    #: a message the app shows with this flag (e.g. mental-health help)
    message: str | None = None
    #: `query_only`: judged on the user's query, never on a disease name (adult bed wetting:
    #: a child's bed wetting follows the child rules, so the disease itself is not red-flagged)
    query_only: bool = False
    #: the flag does not fire if any term of these flags occurs (e.g. a child word)
    unless_flags: tuple[str, ...] = ()


_ZERO_WIDTH = dict.fromkeys(map(ord, "​‌‍﻿"))
_PUNCT = re.compile(r"[-‐‑–—_/\\,;:!?()\[\]{}\"'“”‘’।]+")


def _nfc(s: str) -> str:
    """NFC, lower case, zero-width joiners removed, hyphens and punctuation as spaces
    ('chest-pain' = 'chest pain')."""
    s = unicodedata.normalize("NFC", s).translate(_ZERO_WIDTH).lower()
    return " ".join(_PUNCT.sub(" ", s).split())


def _group(spec: dict[str, Any], flag_id: str) -> TermGroup:
    latin = [t for t in spec.get("en", []) + spec.get("bn_roman", []) if t.strip()]
    bengali = [_nfc(t) for t in spec.get("bn", []) if t.strip()]
    if not latin or not bengali:
        raise ValueError(f"{flag_id}: every term group needs English/romanised and Bengali terms")
    return TermGroup(
        tuple(re.compile(r"(?<!\w)" + re.escape(_nfc(t)).replace(r"\ ", r"\s+")
                         + r"(?:s|es)?(?!\w)")  # English plurals: seizures, strokes
              for t in latin),
        tuple(bengali),
        tuple(re.compile(p, re.I) for p in spec.get("patterns", [])),
    )


def load_red_flags(path: Path = DEFAULT_PATH) -> list[RedFlag]:
    """Read and validate the red-flag YAML."""
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    age = tuple(re.compile(p, re.I) for p in data.get("age_patterns", []))
    flags, ids = [], set()
    for f in data["flags"]:
        if f["id"] in ids:
            raise ValueError(f"duplicate red flag id {f['id']}")
        if f["category"] not in CATEGORIES:
            raise ValueError(f"{f['id']}: unknown category {f['category']}")
        if f.get("unless_age") and not age:
            raise ValueError(f"{f['id']}: unless_age needs top-level age_patterns")
        ids.add(f["id"])
        specs = f["all_of"] if "all_of" in f else [f]
        flags.append(RedFlag(f["id"], f["category"], tuple(_group(s, f["id"]) for s in specs),
                             age if f.get("unless_age") else (), f.get("action"),
                             f.get("message"), bool(f.get("query_only")),
                             tuple(f.get("unless_flags") or ())))
    for f in flags:
        missing = set(f.unless_flags) - ids
        if missing:
            raise ValueError(f"{f.id}: unless_flags names unknown flags {sorted(missing)}")
    return flags


def match_red_flags(query: str, flags: list[RedFlag], *, disease: bool = False) -> list[str]:
    """Ids of every red flag the query triggers (empty list = no red flag). With
    `disease=True` the text is a disease name (KB records): `query_only` flags are skipped."""
    q = _nfc(query)
    by_id = {f.id: f for f in flags}
    out = []
    for f in flags:
        if disease and f.query_only:
            continue
        if not all(g.matches(q) for g in f.groups) or any(p.search(q) for p in f.unless_age):
            continue
        if any(g.matches(q) for u in f.unless_flags for g in by_id[u].groups):
            continue
        out.append(f.id)
    return out


def flag_messages(query: str, flags: list[RedFlag]) -> list[str]:
    """Messages the app must show for the flags the query triggers (e.g. mental-health help)."""
    fired = set(match_red_flags(query, flags))
    return [f.message for f in flags if f.id in fired and f.message]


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


def load_cautions(path: Path = DEFAULT_PATH) -> list[Caution]:
    """Read the `cautions` section of the red-flag YAML."""
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    out = []
    for c in data.get("cautions", []):
        if c["action"] != "hide_dose":
            raise ValueError(f"{c['id']}: unknown action {c['action']}")
        out.append(Caution(c["id"], c["action"], c["message"], _group(c, c["id"])))
    return out


def match_cautions(query: str, cautions: list[Caution]) -> list[Caution]:
    """Cautions the query triggers."""
    q = _nfc(query)
    return [c for c in cautions if c.group.matches(q)]

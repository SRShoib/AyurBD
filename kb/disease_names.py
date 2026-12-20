"""Every string a disease can be called by, and the keys used to match user text against it.

Shared by the resolver, the vector index and the eval-set checks, so all three agree on what
counts as an exact name match.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import yaml

from kb.schema import Disease
from kb.textnorm import clean_spaces, translit_key

GROUPS_PATH = Path(__file__).with_name("config") / "disease_groups.yaml"

_ZERO_WIDTH = dict.fromkeys(map(ord, "​‌‍﻿"))
_PUNCT = re.compile(r"[-‐‑–—_/\\,.;:!?()\[\]{}\"'“”‘’।]+")
_PARENS = re.compile(r"\(([^)]*)\)")


@dataclass(frozen=True)
class NameString:
    """One name of a disease and where it came from."""

    text: str
    kind: str  # english | ayurvedic | bangla | synonym


def normalise(text: str) -> str:
    """NFC, lower case, no zero-width characters, punctuation as spaces."""
    s = unicodedata.normalize("NFC", text).translate(_ZERO_WIDTH).lower()
    return clean_spaces(_PUNCT.sub(" ", s))


def match_keys(text: str) -> set[str]:
    """Keys under which two spellings count as the same name. Bengali-script text only gets
    the normalised key; Latin text also gets the transliteration key."""
    plain = normalise(text)
    if not plain:
        return set()
    keys = {plain}
    if plain.isascii():
        t = translit_key(plain)
        if len(t) >= 3:  # very short keys collide ('du', 'gu')
            keys.add("~" + t)
    return keys


def split_english(name: str) -> list[str]:
    """The full printed name plus its parts: 'Piles/ Hemorrhoids' -> Piles, Hemorrhoids;
    'Ringworm (Dad)' -> Ringworm, Dad."""
    parts = [name]
    inner = _PARENS.findall(name)
    outer = _PARENS.sub(" ", name)
    for chunk in [outer, *inner]:
        parts.extend(re.split(r"/|&", chunk))
    out: list[str] = []
    for p in (clean_spaces(p) for p in parts):
        if p and p not in out:
            out.append(p)
    return out


def name_strings(d: Disease) -> list[NameString]:
    """All names of one disease record, split English forms included, without duplicates."""
    raw = [NameString(p, "english") for p in split_english(d.name_english)]
    if d.name_ayurvedic:
        raw.append(NameString(d.name_ayurvedic, "ayurvedic"))
    raw += [NameString(n, "bangla") for n in d.names_bangla]
    raw += [NameString(n, "synonym") for n in d.synonyms]
    seen: set[str] = set()
    out = []
    for n in raw:
        key = normalise(n.text)
        if key and key not in seen:
            seen.add(key)
            out.append(n)
    return out


def load_ask_terms(path: Path = GROUPS_PATH) -> frozenset[str]:
    """Match keys of the words that are too broad to resolve on their own."""
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return frozenset(k for t in data.get("ask_terms", []) for k in match_keys(t))


def load_groups(diseases: dict[str, Disease], path: Path = GROUPS_PATH
                ) -> dict[str, tuple[str, ...]]:
    """disease id -> ids of its whole group (itself only if ungrouped). Rejects unknown ids,
    an id in two groups and a group mixing red-flagged and other diseases."""
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    out = {i: (i,) for i in diseases}
    seen: set[str] = set()
    for group in data["groups"]:
        unknown = [i for i in group if i not in diseases]
        if unknown:
            raise ValueError(f"unknown disease ids in group: {unknown}")
        if seen & set(group):
            raise ValueError(f"disease id in two groups: {sorted(seen & set(group))}")
        if len({diseases[i].red_flag for i in group}) > 1:
            raise ValueError(f"group mixes red-flagged and other diseases: {group}")
        seen |= set(group)
        for i in group:
            out[i] = tuple(group)
    return out

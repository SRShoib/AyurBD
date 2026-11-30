"""Text normalisation for matching names across sources.

`translit_key` is deliberately coarse: it maps common romanisation variants of the same
Sanskrit/Bangla name to one key (Punarnavasava / Punarnavashava, Kwatha / Kvatha,
Lauha / Louha / Loha, Arishta / Arista). Records are only merged automatically on an exact
key match; groups that merge different spellings are listed for human review in normalize.
"""

from __future__ import annotations

import re
import unicodedata

# Ordered rewrite rules applied to the lowercase, diacritic-free, letters-only string.
_RULES: list[tuple[str, str]] = [
    ("ksh", "ks"),
    ("sh", "s"),
    ("kh", "k"),
    ("gh", "g"),
    ("chh", "c"),
    ("ch", "c"),
    ("jh", "j"),
    ("th", "t"),
    ("dh", "d"),
    ("ph", "p"),
    ("bh", "b"),
    ("w", "b"),
    ("v", "b"),  # Bangla romanisation writes b for v (Bati = Vati, Sanjibani = Sanjivani)
    ("ee", "i"),
    ("oo", "u"),
    ("au", "o"),
    ("ou", "o"),
    ("aa", "a"),
]
_DOUBLE = re.compile(r"(.)\1+")
_NON_LETTER = re.compile(r"[^a-z ]+")


def strip_diacritics(text: str) -> str:
    """Remove combining marks: 'Drākṣāsava' -> 'Draksasava'."""
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(c for c in decomposed if not unicodedata.combining(c))


def clean_spaces(text: str) -> str:
    """Collapse runs of whitespace to single spaces and strip the ends."""
    return " ".join(text.split())


def translit_key(name: str) -> str:
    """A coarse matching key for a romanised Ayurvedic name (see module docstring)."""
    s = strip_diacritics(name).lower()
    s = _NON_LETTER.sub(" ", s)
    words = []
    for w in s.split():
        for a, b in _RULES:
            w = w.replace(a, b)
        w = _DOUBLE.sub(r"\1", w)
        if len(w) > 3 and w.endswith("a"):  # Bangla romanisation drops the final a
            w = w[:-1]
        words.append(w)
    return "".join(words)


def species_key(scientific_name: str) -> str:
    """'Terminalia CHEBULA Retz.' -> 'terminalia chebula' (genus + epithet, lowercase)."""
    s = strip_diacritics(scientific_name).replace("×", " ")
    words = re.findall(r"[A-Za-z-]+", s)
    return " ".join(w.lower() for w in words[:2])

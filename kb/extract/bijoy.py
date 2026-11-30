"""Convert legacy Bijoy (SutonnyMJ ASCII) Bangla text to Unicode Bengali.

The Ayurvedic Pharmacopeia of Bangladesh PDFs store Bangla names in Bijoy encoding, e.g.
`fvs` = ভাং, `‡LRyi` = খেজুর. Bijoy writes some vowel signs (ি ে ৈ) before the consonant
cluster and the reph (র্) after it; Unicode needs the opposite order, so conversion is:
1. map Bijoy characters/sequences to Unicode (longest sequence first),
2. move each reph before the consonant cluster it was written after,
3. move each prefix vowel sign after the consonant cluster that follows it,
4. join ে + া -> ো and ে + ৗ -> ৌ.

Only the characters seen in the APB monographs (plus common neighbours) are mapped; any
leftover ASCII letter is reported by `convert`, so a name is never silently half-converted.
Every converted name is listed for human review.
"""

from __future__ import annotations

import re
import unicodedata

# Multi-character sequences first, then single characters.
_SEQ: dict[str, str] = {
    "Av": "আ",
    "iæ": "রু",
    "iƒ": "রূ",
    "¤ø": "ম্ল",
    "¤ú": "ম্প",
    "¯ú": "স্প",
    "šÍ": "ন্ত",
    "š‘": "ন্তু",
    "›`": "ন্দ",
    "›U": "ন্ট",
    "›V": "ন্ঠ",
    "›W": "ন্ড",
}
_CHAR: dict[str, str] = {
    # independent vowels
    "A": "অ", "B": "ই", "C": "ঈ", "D": "উ", "E": "ঊ", "F": "ঋ", "G": "এ", "H": "ঐ",
    "I": "ও", "J": "ঔ",
    # consonants
    "K": "ক", "L": "খ", "M": "গ", "N": "ঘ", "O": "ঙ", "P": "চ", "Q": "ছ", "R": "জ",
    "S": "ঝ", "T": "ঞ", "U": "ট", "V": "ঠ", "W": "ড", "X": "ঢ", "Y": "ণ", "Z": "ত",
    "_": "থ", "`": "দ", "a": "ধ", "b": "ন", "c": "প", "d": "ফ", "e": "ব", "f": "ভ",
    "g": "ম", "h": "য", "i": "র", "j": "ল", "k": "শ", "l": "ষ", "m": "স", "n": "হ",
    "o": "ড়", "p": "ঢ়", "q": "য়", "r": "ৎ", "s": "ং", "t": "ঃ", "u": "ঁ",
    # vowel signs (w, ‡, †, ˆ, ‰ are written before the consonant)
    "v": "া", "w": "ি", "x": "ী", "y": "ু", "z": "ু", "~": "ূ", "ƒ": "ূ", "„": "ৃ",
    "‡": "ে", "†": "ে", "ˆ": "ৈ", "‰": "ৈ", "Š": "ৗ",
    # conjuncts
    "³": "ক্ত", "µ": "ক্র", "¶": "ক্ষ", "ÿ": "ক্ষ", "½": "ঙ্গ", "¼": "ঙ্ক", "Ä": "ঞ্জ",
    "Â": "ঞ্চ", "Æ": "ট্ট", "Ë": "ত্ত", "Î": "ত্র", "Ï": "দ্দ", "×": "দ্ধ", "Ù": "দ্ম",
    "Û": "ণ্ড", "Þ": "প্ট", "ß": "প্ত", "ô": "ষ্ঠ", "ó": "ষ্ট", "û": "হু", "Á": "জ্ঞ",
    # half forms and phala signs (a doubled hasanta is collapsed afterwards)
    "š": "ন্", "›": "ন্", "¤": "ম্", "¯": "স্", "®": "ষ্",
    "Í": "্ত", "‘": "্তু", "’": "্থ", "ú": "্প",
    "¨": "্য", "ª": "্র", "Ö": "্র", "«": "্র", "ø": "্ল", "¬": "্ল", "¦": "্ব", "Ÿ": "্ব",
    "^": "্ব", "¥": "্ম", "œ": "্ন", "©": "\u0000",  # reph placeholder
    "&": "্",
}
_PREFIX = "িেৈ"
_CONS = "কখগঘঙচছজঝঞটঠডঢণতথদধনপফবভমযরলশষসহড়ঢ়য়ৎ"
_NUKTA = "়"  # ড় ঢ় য় may be stored as consonant + nukta
_C = f"[{_CONS}]{_NUKTA}?"
_CLUSTER = f"{_C}(?:্{_C})*"
_REPH = re.compile(f"({_CLUSTER})\u0000")
_PREFIX_RE = re.compile(f"([{_PREFIX}])({_CLUSTER})")
_ASCII_LEFT = re.compile(r"[A-Za-z~`_^&|¡-ÿ‘’“”„†‡ˆ‰Šƒ›šœŸ]")
_INVALID = re.compile("[া-ৌ]্")  # hasanta after a vowel sign


def _map(text: str) -> str:
    out, i = [], 0
    keys = sorted(_SEQ, key=len, reverse=True)
    while i < len(text):
        for k in keys:
            if text.startswith(k, i):
                out.append(_SEQ[k])
                i += len(k)
                break
        else:
            out.append(_CHAR.get(text[i], text[i]))
            i += 1
    return "".join(out).replace("্্", "্")


def bijoy_to_unicode(text: str) -> str:
    """Convert one Bijoy-encoded string to Unicode Bengali."""
    s = _map(text)
    s = _REPH.sub(lambda m: "র্" + m[1], s)
    s = _PREFIX_RE.sub(lambda m: m[2] + m[1], s)
    s = s.replace("ো", "ো").replace("ৌ", "ৌ")  # ো ৌ
    return unicodedata.normalize("NFC", s.replace("\u0000", "র্"))


def convert(text: str) -> tuple[str, list[str]]:
    """Convert and return (unicode, problems): unmapped characters or invalid sequences."""
    out = bijoy_to_unicode(text)
    problems = sorted(set(_ASCII_LEFT.findall(out)))
    if _INVALID.search(out):
        problems.append("hasanta after vowel sign")
    return out, problems

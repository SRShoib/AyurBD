"""Read the ages stated in a query (English, Bangla, romanised Bangla).

One parser feeds all three age rules (under 5 -> red flag, 5-15 -> no dose, child named without
an age -> ask), so an age can never silence the question without also being classified.

A number with a unit is an age when the text says so ('3 year old', 'age 8 months', 'বয়স ৩ বছর',
'2 bochor boyos'), when it stands next to a child word ('son is 3 years', '২ বছর বাচ্চা'), or
as a Bangla genitive ('৮ মাসের'). It is a duration when the text says so ('for 3 years',
'৩ বছর ধরে', '৩ মাসের ব্যথা').

Commas and full stops matter: an age is never read across one ('I am 30, son has cough'), and a
speaker's own adult age is never a child's. Input is the user's own text.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import yaml

#: common Bangla typing slips, read as one spelling: ঁ left out, ী/ি, ূ/ু, ণ/ন, শ/ষ/স
_SLIPS = str.maketrans({"ঁ": None, "ী": "ি", "ূ": "ু", "ণ": "ন", "শ": "স", "ষ": "স"})
#: ড় and ঢ় are read as র; after NFC each is a letter and a nukta, so `translate` cannot do it
_RRA = ("\u09a1\u09bc", "\u09a2\u09bc")


def fold_bn(text: str) -> str:
    """NFC with the usual Bangla typing slips folded. Queries, listed words and patterns all go
    through it, so no word needs two spellings."""
    text = unicodedata.normalize("NFC", text).translate(_SLIPS)
    for letter in _RRA:
        text = text.replace(letter, "\u09b0")
    return text


def fold_pattern(pattern: str) -> str:
    """`fold_bn` for a regex: an optional ঁ goes with its '?'."""
    return fold_bn(pattern.replace("ঁ?", ""))


def _c(pattern: str) -> re.Pattern[str]:
    return re.compile(fold_pattern(pattern))


_BN_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")

_YEAR = r"years?|yrs?|yo|y o|বছর|বৎসর|bochor|bochhor|bosor|boshor|botsor"
_MONTH = r"months?|mos?|mons?|mths?|mnths?|মাস|mash|maas|mas"
_WEEK = r"weeks?|wks?|সপ্তাহ|soptaho?|shoptaho?"
_DAY = r"days?|দিন|din"
#: units as they appear; Bangla units may carry 'ের'/'এর', romanised ones 'er'
_UNIT = rf"(?:{_YEAR}|{_MONTH}|{_WEEK}|{_DAY})"
_SUFFIX = r"(?:\s*(?P<gen>ের|এর|er\b|r\b))?"
_HALF = r"(?:(?:and\s+|n\s+)?(?:a\s+)?half\s+)"

_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
    "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
    "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
    "ek": 1, "dui": 2, "tin": 3, "char": 4, "pach": 5, "panch": 5, "choy": 6, "chhoy": 6,
    "sat": 7, "at": 8, "noy": 9, "dosh": 10, "egaro": 11, "baro": 12, "tero": 13,
    "choddo": 14, "ponero": 15, "der": 1, "derh": 1, "arai": 2,
    "এক": 1, "দুই": 2, "তিন": 3, "চার": 4, "পাঁচ": 5, "ছয়": 6, "সাত": 7, "আট": 8, "নয়": 9,
    "দশ": 10, "এগারো": 11, "বারো": 12, "তেরো": 13, "চৌদ্দ": 14, "চোদ্দ": 14, "পনেরো": 15,
    "ষোল": 16, "ষোলো": 16, "দেড়": 1, "আড়াই": 2, "দু": 2, "পাচ": 5, "এগার": 11, "বার": 12,
    "তের": 13, "পনের": 15, "সতের": 17, "আঠার": 18, "উনিশ": 19, "বিশ": 20, "কুড়ি": 20,
}
_WORDS = {fold_bn(k): v for k, v in _WORDS.items()}
_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70,
         "eighty": 80, "ninety": 90}
_NOT_IN_A_WORD = r"(?<![a-zঀ-৿])"
_WORD = _c(_NOT_IN_A_WORD + "(" + "|".join(sorted(_WORDS, key=len, reverse=True)) + ")"
           + rf"(?=\s*{_HALF}?(?:{_UNIT}))")
_TEN = _c(rf"\b({'|'.join(_TENS)})(?:\s+(one|two|three|four|five|six|seven|eight|nine))?"
          rf"(?=\s*{_HALF}?(?:{_UNIT}))")
#: words people put between 'age' and the number; every age pattern accepts the same ones
FILLERS = ("is", "of", "about", "around", "almost", "nearly", "approximately", "approx", "roughly",
           "only", "just", "like", "now", "currently", "holo", "hocche", "matro", "prai", "ekhon",
           "akhon", "প্রায়", "হল", "হলো", "হচ্ছে", "এখন", "মাত্র")
_FILLER = "(?:" + "|".join(sorted(FILLERS, key=len, reverse=True)) + ")"
#: a number word after 'age' needs no unit ('বয়স আড়াই', 'age three'); not 'at' (= 8 romanised)
_WORD_AFTER_AGE = _c(rf"(?P<lead>(?:\bage[d]?|বয়স|\bboyosh?)\s+(?:{_FILLER}\s+)*)(?P<word>"
                     + "|".join(sorted((w for w in _WORDS if w != "at"), key=len, reverse=True))
                     + r")(?![a-zঀ-৿])")
_SARE = _c(_NOT_IN_A_WORD + r"(?:সাড়ে|share|sare|saray)\s+")
_UNIT_AND_HALF = _c(r"\b(year|month)s?\s+(?:and\s+|n\s+)(?:a\s+)?half\b")
_N_AND_HALF = _c(rf"(\d+)\s+(?:1\s+2\s+|½\s*|{_HALF})(?={_UNIT})")
_A_UNIT = _c(r"\ban?\s+(?=(?:year|month|week|day)s?\s+(?:old|of age)\b)")

_WORDS_FILE = Path(__file__).with_name("red_flags.yaml")
_LATIN_END = r"(?:r|er|der|ti|ta|tar|tir|tike|take|gulo|guli|ra|ke)*[oi]?(?![a-z])"
_BN_END = r"(?:টি|টা|টির|টার|টিকে|টাকে|গুলো|গুলি|দের|রা|র|ের|কে)*[ওই]?(?![ঀ-৿])"
_LATIN_END_NO_PLURAL = r"(?:r|er|ti|ta|tar|tir|tike|take|ke)*[oi]?(?![a-z])"
_BN_END_NO_PLURAL = r"(?:টি|টা|টির|টার|টিকে|টাকে|র|ের|কে)*[ওই]?(?![ঀ-৿])"
_MINE = r"(?:আমার|আমাদের|amar|amader)\s+(?:(?:ছোট|বড়|choto|boro)\s+)?"


def _child_pattern() -> str:
    """The regex of `child_words` in red_flags.yaml, with the endings the language adds."""
    words = yaml.safe_load(_WORDS_FILE.read_text(encoding="utf-8"))["child_words"]
    alone, plain = set(words["no_plural"]), set(words["no_emphasis"])

    def ending(word: str, usual: str, no_plural: str) -> str:
        # 'পোলাও' / 'polao' is rice, not a child with an emphatic ending
        not_rice = r"(?!(?:ও|o)(?![a-zঀ-৿]))" if word in plain else ""
        return not_rice + (no_plural if word in alone else usual)

    def spaced(word: str) -> str:
        return r"\s*".join(map(re.escape, word.split()))

    out = [rf"{spaced(w)}(?:s|es)?(?![a-z])" for w in words["en"]]
    out += [spaced(w) + ending(w, _LATIN_END, _LATIN_END_NO_PLURAL) for w in words["bn_roman"]]
    out += [rf"{spaced(w)}[ঀ-৿]*" for w in words["bn_stem"]]
    out += [spaced(w) + ending(w, _BN_END, _BN_END_NO_PLURAL) for w in words["bn"]]
    out += [rf"{_MINE}(?:মেয়ে(?:দের|রা|গুলো)|meye(?:der|ra|gulo))(?![a-zঀ-৿])"]
    return r"(?<![a-zঀ-৿])(?:" + "|".join(out) + ")"


_CHILD = _child_pattern()
CHILD_WORD = _c(_CHILD)
#: relatives who may be adults: their age counts, but naming them asks nothing
_KIN = (r"(?<![a-zঀ-৿])(?:(?:brothers?|sisters?|cousins?|bhai|bon)(?:r|er)?(?![a-z])|"
        r"(?:ভাই|বোন|কাজিন)(?:টি|টা|য়ের|ের|র)?(?![ঀ-৿]))")
_KIN_WORD = _c(_KIN)
_PRONOUN = r"(?<![a-z])(?:he|she) (?:is|s)(?![a-z])"
#: anything an age can stand next to
_PERSON = rf"(?:{_CHILD}|{_KIN}|{_PRONOUN})"
_ANY_PERSON = _c(_PERSON)
#: the speaker giving their own age, fillers allowed: 'I am now', 'আমার বয়স এখন'
_SPEAKER = _c(
    r"(?:\bi\s*am|\bi m|\bim|\bmy age|আমার (?:এখন )?বয়স|আমি|\bami|\bamr (?:boyos|boyosh|age)|"
    r"\bamar (?:ekhon )?(?:boyos|boyosh|bosh|age))"
    rf"(?:\s+(?:{_FILLER}|aged|turned|a|an|ekjon|একজন))*\s*$")
#: the child word is the speaker: 'a 25 year old girl', '২৫ বছরের মেয়ে'
_SELF_EN = _c(r"^\s*old\s+(?:girl|boy)(?![a-z])")
_SELF_BN = _c(r"^\s*(?:meye|chele|chhele|মেয়ে|ছেলে)(?![a-zঀ-৿])")

#: 'বয়সী', 'বয়সীদের', 'বয়সে', 'boyosher' are all the word 'age'
_BOYOS = r"(?:বয়স(?:ী|ি|সী)?(?:দের|ের|েই|ে|র)?|boyos[ih]*(?:er|r|e)?|boyesh?|boyosh[ei]?r?|bosh)"
#: 'age'/'boyos' followed by a number introduces that number, not the one before it
_MARK_AFTER = _c(rf"^\s*(?:(?:old|olds)\b|of age\b|(?:age\b|{_BOYOS})(?![a-zঀ-৿])"
                 rf"(?!\s*(?:{_FILLER}\s+)*\d))")
_AGE_BEFORE = _c(rf"(?:\bage[d]?|{_BOYOS})\s*(?:{_FILLER}\s+)*$")
_DURATION_AFTER = _c(
    r"^\s*(?:ধরে|যাবত|যাবৎ|থেকে|পুরনো|পুরোনো|পুরাতন|আগে|(?:dhore|dhorey|theke|purono|purano|ago|back)\b)")
#: a symptom after the number reads as a duration only when no person is named before it:
#: 'ভাই ৩ বছর কাশি' may be a three-year-old, '৩ বছর কাশি' is a long cough
_SYMPTOM_AFTER = _c(r"^\s*(?:ব্যথা|ব্যাথা|সমস্যা|রোগ(?!ী)|ডায়াবেটিস|বেশি|বেশী|কাশি|জ্বর|সর্দি|গ্যাস|"
                    r"অ্যালার্জি|চুলকানি)")
_DURATION_BEFORE = _c(
    r"(?:\b(?:for|since|past|last|from)|গত|বিগত)\s+"
    r"(?:(?:the|about|around|almost|nearly|more than|over|প্রায়)\s+)*$")
_CHILD_AFTER = _c(rf"^\s*(?:(?:old|olds|er|এর|of age|age|{_BOYOS})\s+)*{_PERSON}")
_CHILD_BEFORE = _c(
    rf"{_PERSON}(?:\s+(?:{_FILLER}|s|was|who|aged?|now|just|only|about|around|almost|nearly|turned|"
    rf"er|r|boyos|boyosh|boyesh|bosh|holo|ekhon|akhon|matro|বয়স|এর|হলো|এখন|মাত্র))*\s*$")

_SHORT_UNIT = _c(f"{_WEEK}|{_DAY}")
_MENTION = _c(rf"(?<![\d.])(?P<n>\d{{1,3}})\s*(?P<unit>{_UNIT}){_SUFFIX}(?![a-z])")
_AGE_NO_UNIT = _c(rf"(?:\bage[d]?|বয়স(?:ী|ের|টা)?|\bboyosh?)\s*(?:{_FILLER}\s+)*"
                  rf"(?<![\d.])(?P<n>\d{{1,2}})(?!\d)(?!\s*(?:{_UNIT}))")


_KG = r"(?:kgs?|kilos?|kilograms?|কেজি)"
#: a child's weight said of a person ('she is 8 kg', 'আমার ছেলে ১০ কেজি') is read as an age band
_WEIGHT = _c(
    rf"(?:(?<![a-z])(?:he|she|they)|{_KIN}|{_CHILD})"
    rf"(?:\s+(?:who|is|s|are|has|have|a|weighs?|weight|er|এর|ওজন|ojon|{_FILLER}))*"
    rf"\s+(?P<n>\d{{1,3}})\s*{_KG}(?![a-z])")
#: 'she is 2 and has fever', 'my brother who is 4': a number of 15 or less after a person is an
#: age unless it counts something else ('one of', '3 days', '2 times'). A wrong reading only
#: refers the user or asks the age, so the reading is generous.
_BARE_AGE = _c(
    rf"(?:(?<![a-z])(?:he|she|they)|{_KIN})(?:\s+(?:who|just|only|has|have))*\s+(?:is|s|are|turned)"
    rf"(?:\s+(?:turned|{_FILLER}))*\s+(?P<n>\d{{1,2}}|"
    + "|".join(sorted((w for w in _WORDS if w != "at"), key=len, reverse=True))
    + r")(?![a-zঀ-৿\d])"
    + rf"(?!\s*(?:%|(?:of|percent|times?|{_KG}|{_UNIT})(?![a-z])))")
#: form-style labels, rewritten so the number follows 'age'
_LABEL_UNIT = _c(r"\bage\s+(?:in\s+)?(years?|yrs?|months?)\s+(?:is\s+)?(\d{1,3})")
_LABEL_OF = _c(r"\bage of ((?:the |my )?(?:patient|child|kid|son|daughter|baby))\b")


@dataclass(frozen=True)
class Age:
    """One stated age in years; `tied` when it stands next to a child word (or a relative),
    `claimed` when it is the speaker's or a brother's or sister's."""

    years: float
    tied: bool
    span: tuple[int, int]
    claimed: bool = False
    #: may describe a child named after it: under 16, or linked by 'old', 'yo' or 'ের'
    forward: bool = True


_ZERO_WIDTH = dict.fromkeys((0x200B, 0x200C, 0x200D, 0xFEFF))
_ABBREVIATION = _c(r"\b(yrs?|mos?|mths?|wks?|approx)\.")
_Y_O = _c(r"\by\s*\.\s*o\b\.?")
_GLUED_OLD = _c(r"(year|yr|month|mth)(s?)old\b")
_DECIMAL = _c(rf"(\d+)(?:\.\d{{1,2}}|,\d(?=\s*(?:{_UNIT}))|\s*½)")
#: '6 m old' is months; a bare 'm' is left alone ('30 M' is male)
_M_OLD = _c(r"(\d)\s*m\s+old\b")
#: a clause boundary, written ' | ': nothing ties an age to a word across it
#: '4-5 years', '৩ থেকে ৪ বছর': the younger end counts
_RANGE = _c(rf"(\d+)\s*(?:-|–|—|\bto\b|\bor\b|থেকে|বা)\s*\d+(?=\s*(?:{_UNIT}))")
_PLUS = _c(r"(\d)\s*\+")
#: 'under 5 year old', '৫ বছরের কম': younger than the number
_UNDER_BEFORE = _c(r"\b(?:under|below|less than)\s+$")
_UNDER_AFTER = _c(r"^\s*(?:(?:er|এর|old)\s+)?(?:কম|নিচে|(?:kom|niche)\b)")
_BOUNDARY = _c(r"[,;!?।|\n]+|\.")
_PUNCTUATION = _c(r"[-‐‑–—_/\\:=()\[\]{}\"'“”‘’]+")


def clauses(text: str) -> str:
    """Lower-cased text with whole numbers, and ' | ' wherever a clause ends."""
    text = fold_bn(text).translate(_ZERO_WIDTH).lower().translate(_BN_DIGITS)
    text = _ABBREVIATION.sub(r"\1 ", _Y_O.sub("yo", text))
    text = _PLUS.sub(r"\1", _DECIMAL.sub(r"\1", text))
    text = _RANGE.sub(r"\1", text)
    text = _BOUNDARY.sub(" | ", text)
    text = _GLUED_OLD.sub(r"\1\2 old", _PUNCTUATION.sub(" ", text))
    return " ".join(_M_OLD.sub(r"\1 months old", text).split())


def canonical(text: str) -> str:
    """`clauses(text)` with number words and halves written as plain whole numbers."""
    text = _LABEL_OF.sub(r"\1 age", _LABEL_UNIT.sub(r"age \2 \1", clauses(text)))
    text = _SARE.sub("", text)
    text = _TEN.sub(lambda m: str(_TENS[m.group(1)] + _WORDS.get(m.group(2) or "", 0)), text)
    text = _UNIT_AND_HALF.sub(r"\1", text)
    text = _WORD.sub(lambda m: str(_WORDS[m.group(1)]), text)
    text = _WORD_AFTER_AGE.sub(lambda m: m["lead"] + str(_WORDS[m["word"]]), text)
    text = _N_AND_HALF.sub(r"\1 ", text)
    return _A_UNIT.sub("1 ", text)


def _in_years(n: int, unit: str) -> float:
    for pattern, per_year in ((_YEAR, 1), (_MONTH, 12), (_WEEK, 52), (_DAY, 365)):
        if re.fullmatch(fold_pattern(pattern), unit):
            return n / per_year
    raise ValueError(f"unknown age unit {unit!r}")


def _alone(before: str, after: str) -> str | None:
    """For an age that is a whole clause of its own ('my brother, 4 years, has cough'), the
    clause before it, if that ends with a person; else None."""
    if not before.rstrip().endswith("|") or not re.match(r"\s*(?:old\s*)?(?:\||$)", after):
        return None
    previous = before.rstrip().rstrip("|")
    return previous if _CHILD_BEFORE.search(previous) else None


def ages(text: str) -> list[Age]:
    """Every age stated in `text` (spans refer to `canonical(text)`)."""
    text = canonical(text)
    out = []
    for m in _MENTION.finditer(text):
        before, after = text[: m.start()], text[m.end():]
        years = _in_years(int(m["n"]), m["unit"])
        if _UNDER_BEFORE.search(before) or _UNDER_AFTER.search(after):
            years = max(years - 0.01, 0)
        child_after = bool(_CHILD_AFTER.search(after))
        previous = _alone(before, after)
        child_before = bool(_CHILD_BEFORE.search(before)) or previous is not None
        # an adult's age reaches a child named after it only through 'old', 'yo' or 'ের':
        # 'aged 30 years, son ...' is the parent's age, '30 year old son' the son's
        linked = (m["unit"] in ("yo", "y o") or m["gen"] in ("ের", "এর", "er")
                  or bool(re.match(r"\s*olds?\b", after)))
        forward = years < 16 or linked
        if not forward:
            child_after = False
            if previous is not None:  # 'one daughter, 32 years' may be the parent's age
                previous, child_before = None, bool(_CHILD_BEFORE.search(before))
        tied = child_after or child_before
        if m["unit"] in ("yo", "y o") or _MARK_AFTER.search(after) or _AGE_BEFORE.search(before):
            is_age = True
        elif _DURATION_AFTER.search(after):
            is_age = False
        elif _SHORT_UNIT.fullmatch(m["unit"]):
            # '3 days' is a duration unless it describes the child: '10 diner baccha'
            is_age = bool(m["gen"]) and child_after
            tied = is_age
        elif child_after:
            is_age = True
        elif _DURATION_BEFORE.search(before) or (_SYMPTOM_AFTER.search(after)
                                                 and not child_before):
            is_age = False
        else:
            is_age = child_before or (m["gen"] in ("ের", "এর")
                                      and m["unit"] in ("বছর", "বৎসর", "মাস"))
        if is_age and years <= 120:
            out.append(_owned(text, Age(years, tied, m.span(), forward=forward), m["gen"]))
    for m in _AGE_NO_UNIT.finditer(text):
        before, after = text[: m.start()], text[m.end():]
        tied = bool(_CHILD_BEFORE.search(before)) or _alone(before, after) is not None
        out.append(_owned(text, Age(int(m["n"]), tied, m.span(), forward=int(m["n"]) < 16)))
    for m in _BARE_AGE.finditer(text):
        n = int(m["n"]) if m["n"].isdigit() else _WORDS[m["n"]]
        if n <= 15:
            tied = bool(_CHILD_BEFORE.search(text[: m.start("n")]))
            out.append(_owned(text, Age(n, tied, m.span("n"))))
    for m in _WEIGHT.finditer(text):
        # up to 15 kg: treated as under 5; up to 30 kg: no dose. A weight never answers the
        # question how old a child is (`claimed`)
        kg = int(m["n"])
        if kg <= 30:
            out.append(Age(4 if kg <= 15 else 10, False, m.span("n"), True, False))
    return out


def _owned(text: str, age: Age, gen: str | None = None) -> Age:
    """Mark whose age it is when it is not a child's: the speaker's, or a brother's/sister's."""
    start, end = age.span
    before, after = text[:start], text[end:]
    speaker = bool(_SPEAKER.search(before))
    itself = _SELF_EN.search(after) or (gen in ("ের", "er") and _SELF_BN.search(after))
    if speaker and age.years >= 16 and not itself:
        return Age(age.years, False, age.span, True, False)
    previous = _alone(before, after)
    left = _CHILD_BEFORE.search(before if previous is None else previous)
    right = _CHILD_AFTER.search(after)
    kin = any(m and _KIN_WORD.search(m.group()) for m in (left, right))
    return Age(age.years, age.tied, age.span, speaker or kin, age.forward)


def under_five(found: list[Age]) -> bool:
    return any(a.years < 5 for a in found)


def five_to_fifteen(found: list[Age]) -> bool:
    return any(5 <= a.years < 16 for a in found)


_PLURAL = _c(
    r"(?:children|kids|sons|daughters|boys|girls|babies|nephews|nieces|kiddos|little ones|twins|"
    r"(?:দের|রা|গুলো|গুলি|der|ra|gulo|guli)[ওইoi]?)$|ছেলে\s*মেয়ে|ছেলেপুলে|chele\s*meye|chelepule|"
    r"যমজ|জমজ|jomoj|পোলাপান|পোলাপাইন|polapan|polapain")
_ADJECTIVE = r"(?:(?:ছোট|বড়|little|small|young|choto|boro)\s+)*"
_COUNT_BEFORE = _c(
    r"(?:(?<![a-z\d])(?:two|three|four|both|2|3|4|dui|duita|duiti|duto|duta|dujon|duijon|du jon|"
    r"tin|tinta|tinjon)(?![a-z])|"
    r"দুই|দুটো|দুটি|দু|তিন|উভয়)\s*(?:টি|টা|টো|জন|ta|ti|jon)?\s*" + _ADJECTIVE + "$")
#: words that single one child out of several
_ONE_OF = _c(r"বড়টা|ছোটটা|বড় জন|ছোট জন|একজন|অন্যজন|আরেকজন|\bone of\b|\bthe other\b|\belder\b|"
             r"\byounger\b|\bboro ?ta|\bchoto ?ta|\bekjon")


def _child_mentions(text: str) -> tuple[list[tuple[int, int]], list[bool]]:
    """Where `text` (canonical) names children (adjacent child words count once), and for each
    mention whether it may be more than one child."""
    groups: list[tuple[int, int]] = []
    for m in CHILD_WORD.finditer(text):
        if groups and not text[groups[-1][1]:m.start()].strip():
            groups[-1] = (groups[-1][0], m.end())
        else:
            groups.append((m.start(), m.end()))
    one_of = bool(_ONE_OF.search(text))
    several = [one_of or bool(_PLURAL.search(text[s:e]) or _COUNT_BEFORE.search(text[:s]))
               for s, e in groups]
    return groups, several


def names_several_children(text: str) -> bool:
    """True if the text may speak of more than one child, so one stated age cannot cover all."""
    groups, several = _child_mentions(canonical(text))
    return len(groups) > 1 or any(several)


def every_child_has_an_age(text: str, found: list[Age]) -> bool:
    """True if each child the text names (adjacent child words count once) has an age next to
    it: 'my 30 year old son's daughter' still needs the daughter's age. With one child and one
    age under 16 that is nobody else's, that age is the child's ('my son has cough, age 8')."""
    text = canonical(text)
    # 'two sons', 'বাচ্চাদের': only an age said of all of them ('8 year old kids') counts
    groups, several = _child_mentions(text)
    young = [a for a in found if a.years < 16 and not a.claimed]
    if len(groups) == 1 and len(young) == 1 and not several[0]:
        return True
    tied = [a for a in found if a.tied]
    if not tied:
        return False

    used: set[tuple[int, int]] = set()

    def described(start: int, end: int, many: bool) -> bool:
        for a in tied:
            left, right = a.span
            if a.span in used:  # one stated age describes one child
                continue
            if right <= start and a.forward:
                m = _CHILD_AFTER.search(text[right:end])
                if m and right + m.end() > start:  # this child, not an earlier one
                    used.add(a.span)
                    return True
            if left >= end and not many and _CHILD_BEFORE.search(text[:left].rstrip(" |")):
                if not _ANY_PERSON.search(text[end:left]):
                    used.add(a.span)
                    return True
        return False

    return all(described(*g, many) for g, many in zip(groups, several, strict=True))

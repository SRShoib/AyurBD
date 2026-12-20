"""Reject model output that says anything the retrieved records do not.

Checked: record ids, formulation names, every copied dose (exact text and source), and the free
text, which may hold no number, quantity, frequency, timing, instruction, safety or effect claim,
pregnancy or child statement, other condition, or name of a formulation that was not retrieved.
These are lists of banned wordings, so they can be worded around, and a false statement in plain
words (e.g. an invented mechanism) is not caught. The prompt forbids both; the expert review of
Phase 7 has to judge it.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

from backend.app.rag.models import RecordCard
from backend.app.rag.prompt import RagAnswer
from kb.disease_names import normalise
from kb.textnorm import clean_spaces

_SOURCE_IDS = re.compile(r"\b(BD_TG|BD_EDL|APB_BD(_V\d)?|AYUSH_STG\w*|KOSHA|AFI|MPBD|GRAYU)\b")
_DIGIT = re.compile(r"\d")  # includes Bangla digits
_NUMBER_WORDS = (r"one|two|three|four|five|six|seven|eight|nine|ten|half|quarter|"
                 r"এক|দুই|দু|তিন|চার|পাঁচ|ছয়|সাত|আট|নয়|দশ|আধা|অর্ধেক")
_UNITS = (r"tablets?|pills?|capsules?|spoons?|spoonfuls?|teaspoons?|tablespoons?|grams?|gm|mg|ml|"
          r"drops?|doses?|days?|weeks?|months?|times|"
          r"চামচ|গ্রাম|মিলি|বড়ি|ট্যাবলেট|ফোঁটা|দিন|সপ্তাহ|মাস|বার")
_QUANTITY = re.compile(
    rf"(?<![\w])({_NUMBER_WORDS}|a|an)\s*(a\s+|of\s+|চা\s*)?({_UNITS})(?![a-z])", re.I)
_FREQUENCY = re.compile(
    r"\b(once|twice|thrice|daily|per day|a day)\b|প্রতিদিন|দৈনিক|দিনে", re.I)
_TIMING = re.compile(
    r"\b(every|each)\b|\b(morning|evening|night|bedtime)s?\b|সকাল|বিকাল|বিকেল|রাতে", re.I)
_ADVICE = re.compile(r"\b(take[sn]?|drink|apply|swallow|consume|stop|you (can|should|may|must))\b|"
                     r"খাবেন|খেতে হবে|সেবন|বন্ধ করুন|ব্যবহার করুন", re.I)
_PEOPLE = re.compile(
    r"pregnan|breast ?feed|lactat|\bchild|\binfant|গর্ভ|শিশু|বাচ্চা|স্তন্যদা", re.I)
_CLAIMS = re.compile(
    r"\b(safe|safely|cures?|cured|guarantee\w*|no side effects?|harmless|proven|"
    r"effective\w*|beneficial|suitable|helps?|reliev\w+|heals?)\b|"
    r"কার্যকর|উপকার|উপযোগী|নিরাপদ|পার্শ্বপ্রতিক্রিয়া নেই|নিরাময় কর|সেরে যা|কোনো ক্ষতি নেই", re.I)
_NOT_RECOMMENDED = re.compile(r"not\s+(a\s+|the\s+)?(bangladesh\s+)?recommend\w*|সুপারিশ\s*নয়", re.I)
_RECOMMEND = re.compile(r"recommend\w*|সুপারিশ", re.I)


def formulation_names(names: Iterable[str]) -> frozenset[str]:
    """Normalised formulation names worth searching for in free text (very short ones would
    match ordinary words)."""
    return frozenset(n for n in map(normalise, names) if len(n) >= 6)


def _contains(text: str, phrase: str) -> bool:
    return f" {phrase} " in f" {text} "


def check_text(text: str, *, allowed_names: set[str], all_names: frozenset[str],
               may_recommend: bool, conditions: frozenset[str] = frozenset(),
               other_conditions: frozenset[str] = frozenset()) -> list[str]:
    """Violations in one piece of free text."""
    plain = _SOURCE_IDS.sub(" ", text)
    out = []
    for pattern, what in ((_DIGIT, "number"), (_QUANTITY, "quantity"),
                          (_FREQUENCY, "frequency"), (_CLAIMS, "safety or effect claim"),
                          (_TIMING, "timing"), (_ADVICE, "instruction"),
                          (_PEOPLE, "pregnancy or child statement")):
        m = pattern.search(plain)
        if m:
            out.append(f"{what} in free text: {m.group(0)!r}")
    if not may_recommend and _RECOMMEND.search(_NOT_RECOMMENDED.sub(" ", plain)):
        out.append("calls an information-only preparation recommended")
    norm = normalise(plain)
    # remove the retrieved names first, so a shorter name inside one of them is not reported
    for name in sorted(allowed_names, key=len, reverse=True):
        norm = clean_spaces(f" {norm} ".replace(f" {name} ", " | "))
    foreign = sorted(n for n in all_names - allowed_names if _contains(norm, n))
    if foreign:
        out.append(f"names a preparation that was not retrieved: {foreign}")
    for name in sorted(conditions, key=len, reverse=True):
        norm = clean_spaces(f" {norm} ".replace(f" {name} ", " | "))
    others = sorted(n for n in other_conditions - conditions if _contains(norm, n))
    if others:
        out.append(f"mentions another condition: {others}")
    return out


def check(answer: RagAnswer, cards: list[RecordCard], all_names: frozenset[str], *,
          conditions: frozenset[str] = frozenset(),
          other_conditions: frozenset[str] = frozenset()) -> list[str]:
    """Every violation in a model answer (empty list = accepted)."""
    by_id = {c.record_id: c for c in cards}
    allowed = {normalise(n) for c in cards for n in [*c.names, *c.names_bn]}
    # the overview speaks about all records, so it may say "recommended" only if all are
    all_recommended = all(c.section == "bd_recommended" for c in cards)
    about = {"conditions": conditions, "other_conditions": other_conditions}
    out = check_text(answer.overview, allowed_names=allowed, all_names=all_names,
                     may_recommend=all_recommended, **about)
    seen: set[str] = set()
    for item in answer.items:
        card = by_id.get(item.record_id)
        if card is None:
            out.append(f"unknown record id {item.record_id!r}")
            continue
        if item.record_id in seen:
            out.append(f"record {item.record_id} given twice")
        seen.add(item.record_id)
        if normalise(item.formulation_name) not in {normalise(n) for n in card.names}:
            out.append(f"wrong name for {item.record_id}: {item.formulation_name!r}")
        shown = {(d.source_ref, clean_spaces(d.dose_text)) for d in card.doses if d.dose_text}
        for dose in item.doses:
            if (dose.source_ref, clean_spaces(dose.dose_text)) not in shown:
                out.append(f"dose not in record {item.record_id}: {dose.dose_text!r} "
                           f"{dose.source_ref}")
        out += check_text(item.explanation, allowed_names=allowed, all_names=all_names,
                          may_recommend=card.section == "bd_recommended", **about)
    return out

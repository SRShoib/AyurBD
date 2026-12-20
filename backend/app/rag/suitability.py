"""The Bangladesh suitability score of `kb.bd_fields`, with its fired rules in English and
Bangla. No rule is added or changed here."""

from __future__ import annotations

import re
from dataclasses import dataclass

from kb.bd_fields import suitability
from kb.schema import Formulation, Plant

# (pattern of the rule text written by kb.bd_fields.suitability, Bangla wording)
_BANGLA: tuple[tuple[re.Pattern[str], str], ...] = tuple(
    (re.compile(p), bn) for p, bn in (
        (r"^\+3 listed in (?P<x>.+)$", "+৩ {x}-এ তালিকাভুক্ত"),
        (r"^\+3 main plants are in APB_BD$", "+৩ প্রধান উদ্ভিদগুলো APB_BD-তে আছে"),
        (r"^\+2 plants found in Bangladesh \((?P<x>\d+%) of ingredients\)$",
         "+২ উপাদানের {x} বাংলাদেশে পাওয়া যায়"),
        (r"^\+1 has a Bangla name$", "+১ বাংলা নাম আছে"),
        (r"^Bangladeshi official sources list it, but not for this disease",
         "বাংলাদেশের সরকারি সূত্রে আছে, তবে এই রোগের জন্য নয়: কেবল তথ্যের জন্য"),
        (r"^only Indian sources", "কেবল ভারতীয় সূত্র: তথ্যের জন্য, সুপারিশ নয়"),
    ))
LABELS_BN = {"Bangladesh recommendation": "বাংলাদেশের সুপারিশ", "for information": "তথ্যের জন্য"}


@dataclass(frozen=True)
class SuitabilityView:
    """Score, label and reasons, ready to show."""

    score: int
    recommendable: bool
    label: str
    label_bn: str
    rules: tuple[str, ...]
    rules_bn: tuple[str, ...]


def bangla_rule(rule: str) -> str:
    """The Bangla wording of one rule line; an unknown line is kept in English."""
    for pattern, template in _BANGLA:
        m = pattern.search(rule)
        if m:
            return template.format(**m.groupdict())
    return rule


def explain(f: Formulation, plants: dict[str, Plant], *, disease_id: str) -> SuitabilityView:
    """Score one formulation for one disease."""
    s = suitability(f, plants, disease_id=disease_id)
    return SuitabilityView(s.score, s.recommendable, s.label, LABELS_BN.get(s.label, s.label),
                           tuple(s.rules), tuple(bangla_rule(r) for r in s.rules))

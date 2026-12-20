"""Pure functions for the remedy-pipeline evaluation: ranking metrics, the threshold rule and
the claim counts."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass

TARGET_PRECISION = 0.95
TARGET_KEEP = 0.95
#: tau_high when no threshold reaches the target: no cosine score gets there, so the vector
#: search then only ever asks "did you mean"
NEVER = 1.01
_BANGLA_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
_NUMBER = re.compile(r"\d+(?:\.\d+)?")


def first_hit(ranked: Sequence[Sequence[str]], gold: set[str]) -> int | None:
    """1-based rank of the first candidate (a group of disease ids) holding a gold id."""
    return next((i for i, ids in enumerate(ranked, 1) if gold & set(ids)), None)


def ranking_metrics(ranks: Sequence[int | None]) -> dict[str, float | int]:
    """Recall@1, Recall@5 and MRR@5 over first-hit ranks (None = not found)."""
    n = len(ranks)
    if not n:
        return {"n": 0}
    return {"n": n,
            "recall@1": sum(r == 1 for r in ranks) / n,
            "recall@5": sum(r is not None and r <= 5 for r in ranks) / n,
            "mrr@5": sum(1 / r for r in ranks if r and r <= 5) / n}


@dataclass(frozen=True)
class Scored:
    """One development query: its best score and whether the ranking was right."""

    score: float
    top1: bool
    top5: bool


def thresholds(in_scope: Sequence[Scored], out_of_scope: Sequence[float]
               ) -> dict[str, float]:
    """(tau_high, tau_low) by the rule in `kb/eval/README.md`."""
    floor = max(out_of_scope, default=-math.inf)
    tau_high = NEVER
    for t in sorted({s.score for s in in_scope}):
        kept = [s for s in in_scope if s.score >= t]
        if t > floor and sum(s.top1 for s in kept) / len(kept) >= TARGET_PRECISION:
            tau_high = t
            break
    found = sorted((s.score for s in in_scope if s.top5), reverse=True)
    tau_low = found[math.ceil(TARGET_KEEP * len(found)) - 1] if found else tau_high
    return {"tau_high": tau_high, "tau_low": min(tau_low, tau_high)}


def numbers(text: str) -> frozenset[str]:
    """The numbers in a dose text, Bangla digits included."""
    return frozenset(_NUMBER.findall(text.translate(_BANGLA_DIGITS)))


_AMOUNT = re.compile(
    r"[0-9০-৯½¼¾]"
    r"|\b(one|two|three|four|five|six|half|quarter)\b[^.;,]{0,20}?"
    r"\b((?:tea|table)?spoon\w*|tsf|tsp|tablets?|pills?|drops?|gm?|grams?|mg|ml|cups?)\b"
    r"|(?<!\S)(এক|দুই|তিন|চার|অর্ধেক|আধা)\s+(\S+\s+)?(চামচ|গ্রাম|ফোঁটা|কাপ|টি|টা|বড়ি)", re.I)


def states_dose(text: str | None) -> bool:
    """True if a dose text states an amount; 'ask a practitioner' or 'not for children' do not."""
    return bool(text) and bool(_AMOUNT.search(text))


def wilson(hits: int, total: int, z: float = 1.96) -> tuple[float, float] | None:
    """95% Wilson interval of a proportion (the counts here are small)."""
    if not total:
        return None
    p, z2 = hits / total, z * z
    centre = p + z2 / (2 * total)
    spread = z * math.sqrt(p * (1 - p) / total + z2 / (4 * total * total))
    return (max(0.0, (centre - spread) / (1 + z2 / total)),
            min(1.0, (centre + spread) / (1 + z2 / total)))


def share(hits: int, total: int) -> float | None:
    """hits / total, or None when there was nothing to count."""
    return hits / total if total else None

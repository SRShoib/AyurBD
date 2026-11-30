"""Researcher route rule for STG rows that print no route (`kb/config/route_rules.yaml`).

decided_by: researcher (user decision 2026-11-29). A printed route always wins
(route_basis "source"); the rule only fills `route="oral"` (route_basis "rule") when every
condition in the YAML holds, otherwise the route stays None (shown as route-unclear).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import yaml

DEFAULT_PATH = Path(__file__).resolve().parents[1] / "config" / "route_rules.yaml"


def _words(words: list[str]) -> re.Pattern[str]:
    return re.compile(r"\b(" + "|".join(re.escape(w) for w in words) + r")\b", re.I)


def _stems(words: list[str]) -> re.Pattern[str]:
    return re.compile("|".join(re.escape(w) for w in words), re.I)


@dataclass(frozen=True)
class RouteRule:
    """The compiled oral rule."""

    route: str
    decided_by: str
    form: re.Pattern[str]
    exclude_form: re.Pattern[str]
    exclude_name: re.Pattern[str]
    external_heading: re.Pattern[str]
    empty_anupana: frozenset[str]
    timing: re.Pattern[str]

    def anupana_printed(self, anupana: str | None) -> bool:
        """An anupana (vehicle) is printed: not empty, not '-'/'Nil'/'None', and not only a
        timing phrase ('After food', 'In empty stomach')."""
        if anupana is None:
            return False
        a = anupana.strip().lower()
        if not a or a in self.empty_anupana:
            return False
        rest = self.timing.sub(" ", a)
        return bool(re.search(r"[a-z]{3,}", rest))

    def applies(self, *, drug: str, form: str | None, anupana: str | None,
                headings: list[str | None], cells: list[str | None] | None = None) -> bool:
        """True if all conditions hold (form class, anupana printed, no external heading,
        no excluded word in the name, no external word in the dose/time cells)."""
        if not form or not self.form.search(form) or self.exclude_form.search(form):
            return False
        if not self.anupana_printed(anupana):
            return False
        if any(h and self.external_heading.search(h) for h in [*headings, *(cells or [])]):
            return False
        return not self.exclude_name.search(drug)


def load_route_rule(path: Path = DEFAULT_PATH) -> RouteRule:
    """Read `route_rules.yaml`; the rule must be marked decided_by: researcher."""
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if data.get("decided_by") != "researcher":
        raise ValueError("route_rules.yaml must say decided_by: researcher")
    forms = [w for ws in data["forms"].values() for w in ws]
    return RouteRule(
        route=data["route"], decided_by=data["decided_by"], form=_words(forms),
        exclude_form=_words(data["exclude_form_words"]),
        exclude_name=_words(data["exclude_name_words"]),
        external_heading=_stems(data["external_heading_words"]),
        empty_anupana=frozenset(w.lower() for w in data["empty_anupana"]),
        timing=_stems(data["anupana_timing_phrases"]),
    )

"""Load `kb/safety/hazards.yaml` and find hazards in a drug or ingredient name.

Four levels:
- toxic, heavy_metal: source statements only (APB_BD, KOSHA, BD_TG), quoted verbatim.
- practitioner_only: researcher decision; the dose is hidden, the drug is NOT labelled toxic.
- dose_dependent: researcher decision backed by a source quote; the printed dose is shown with
  "do not exceed this dose" and the quote.
Aliases match as whole words, case-insensitive; Bengali aliases as substrings.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import yaml

DEFAULT_PATH = Path(__file__).with_name("hazards.yaml")
ALLOWED_SOURCES = {"APB_BD_V4", "APB_BD_V5", "KOSHA", "BD_TG"}
KINDS = ("toxic", "heavy_metal", "practitioner_only", "dose_dependent")


@dataclass(frozen=True)
class Hazard:
    """One hazard entry with its matchers."""

    id: str
    kind: str  # one of KINDS
    patterns: tuple[re.Pattern[str], ...]
    evidence: tuple[dict, ...]
    decided_by: str = "source"  # "source" or "researcher"

    @property
    def quote(self) -> str | None:
        """First verbatim source quote, if any (used in the dose-dependent message)."""
        return self.evidence[0]["quote"] if self.evidence else None


def _nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s).lower()


def _pattern(alias: str) -> re.Pattern[str]:
    a = re.escape(_nfc(alias)).replace(r"\ ", r"\s+")
    if any("ঀ" <= c <= "৿" for c in alias):
        return re.compile(a)
    # a fused maha/laghu/brihat prefix ('Mahabhallataka'); aliases of 6+ letters also match as
    # the start of a compound name ('Ahiphena' in 'Ahiphenasob', 'Parada' in 'Paradadi');
    # short aliases ('Bach', 'Kuch') stay whole words
    pre = r"(?<!\w)(?:maha|laghu|brihat|brhat|bruhat)?"
    if len(alias.replace(" ", "")) >= 6 and " " not in alias:
        return re.compile(pre + a)
    return re.compile(pre + a + r"(?!\w)")


def _check_quotes(entry_id: str, ev: list[dict]) -> None:
    if not ev:
        raise ValueError(f"{entry_id}: no evidence")
    for x in ev:
        if x["source_id"] not in ALLOWED_SOURCES or not x.get("quote"):
            raise ValueError(f"{entry_id}: evidence must quote APB_BD, KOSHA or BD_TG")


def load_hazards(path: Path = DEFAULT_PATH) -> list[Hazard]:
    """Read and validate the hazard list."""
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    out: list[Hazard] = []
    for kind in KINDS:
        for e in data.get(kind, []) or []:
            if kind in ("toxic", "heavy_metal"):
                if e.get("decided_by", "source") != "source":
                    raise ValueError(f"{e['id']}: {kind} must be source-backed")
                ev = e.get("evidence") or []
                _check_quotes(e["id"], ev)
                decided = "source"
            else:
                if e.get("decided_by") != "researcher" or not e.get("decision_ref"):
                    raise ValueError(
                        f"{e['id']}: {kind} needs decided_by: researcher and decision_ref")
                if kind == "practitioner_only":
                    if not e.get("reason"):
                        raise ValueError(f"{e['id']}: practitioner_only needs a reason")
                    ev = e.get("where_found") or []
                else:
                    ev = e.get("evidence") or []
                    _check_quotes(e["id"], ev)
                decided = "researcher"
            out.append(Hazard(e["id"], kind, tuple(_pattern(a) for a in e["aliases"]),
                              tuple(ev), decided))
    return out


def find_hazards(name: str, hazards: list[Hazard]) -> list[Hazard]:
    """All hazards whose aliases occur in `name`."""
    n = _nfc(name)
    return [h for h in hazards if any(p.search(n) for p in h.patterns)]

"""Disease group -> what the KB says about it, in three separate lists.

- `bd_recommended`: a Bangladeshi official source gives the formulation for this disease.
- `other`: every other formulation listed for it ("for information").
- `traditional`: MPBD folk uses whose ailment is one of the disease's names, kept apart from
  the classical formulations. Plants the hazard list marks, and the species of
  `plant_use_flags.yaml`, are left out.
Per formulation only the entries for this disease (or not tied to a disease) are kept, one per
source, never merged.
"""

from __future__ import annotations

from dataclasses import dataclass

from backend.app.rag.suitability import SuitabilityView, explain
from kb.bd_fields import bd_entry_for
from kb.disease_names import match_keys, name_strings
from kb.safety.hazards import Hazard, find_hazards
from kb.schema import BD_OFFICIAL_SOURCES, Formulation, Plant, SourcedText
from kb.store import KnowledgeBase


@dataclass(frozen=True)
class Retrieved:
    """One formulation with the entries that apply to the queried disease."""

    formulation: Formulation
    doses: tuple[SourcedText, ...]
    anupana: tuple[SourcedText, ...]
    contraindications: tuple[SourcedText, ...]
    suitability: SuitabilityView


@dataclass(frozen=True)
class TraditionalHit:
    """One plant MPBD reports as used in Bangladesh for the disease."""

    plant_id: str
    scientific_name: str
    name_bn: str | None
    ailments: tuple[str, ...]
    source_ref: str


@dataclass(frozen=True)
class Retrieval:
    """Everything found, already ranked and cut; the totals are before cutting."""

    disease_ids: tuple[str, ...]
    bd_recommended: tuple[Retrieved, ...]
    other: tuple[Retrieved, ...]
    traditional: tuple[TraditionalHit, ...]
    total_bd: int
    total_other: int
    total_traditional: int


def _for_disease(entries: list[SourcedText], disease_ids: set[str]) -> tuple[SourcedText, ...]:
    """Entries for these diseases or for none, Bangladeshi official sources first."""
    kept = [e for e in entries if e.disease_id is None or e.disease_id in disease_ids]
    return tuple(sorted(kept, key=lambda e: e.source_id not in BD_OFFICIAL_SOURCES))


def _retrieved(kb: KnowledgeBase, f: Formulation, disease_ids: tuple[str, ...]) -> Retrieved:
    ids = set(disease_ids)
    # score against the disease a Bangladeshi source names, if any
    disease_id = next((i for i in disease_ids if bd_entry_for(f, i)),
                      next(i for i in disease_ids if i in f.indications))
    return Retrieved(f, _for_disease(f.dose, ids), _for_disease(f.anupana, ids),
                     _for_disease(f.contraindications, ids),
                     explain(f, kb.plants, disease_id=disease_id))


def _rank(r: Retrieved) -> tuple:
    """Higher score first; then entries that carry a dose; then the name."""
    return (-r.suitability.score, not r.doses, r.formulation.name)


def hazardous_plants(kb: KnowledgeBase, hazards: list[Hazard]) -> frozenset[str]:
    """Plants flagged as an ingredient anywhere, or named by the hazard list (scientific
    names only: MPBD's local names are not reliable for hazard matching)."""
    flagged = {i.plant_id for f in kb.formulations.values() for i in f.ingredients
               if i.plant_id and i.hazard_ids}
    named = {p.id for p in kb.plants.values() if find_hazards(p.scientific_name, hazards)}
    return frozenset(flagged | named)


def plants_named(kb: KnowledgeBase, species: frozenset[str]) -> frozenset[str]:
    """Ids of the plants whose scientific name is in `species` (casefolded)."""
    return frozenset(p.id for p in kb.plants.values() if p.scientific_name.casefold() in species)


def _traditional(kb: KnowledgeBase, disease_ids: tuple[str, ...], excluded: frozenset[str]
                 ) -> list[TraditionalHit]:
    keys = {k for i in disease_ids for n in name_strings(kb.diseases[i])
            for k in match_keys(n.text)}
    hits: list[tuple[bool, str, TraditionalHit]] = []
    for p in kb.plants.values():
        if p.id in excluded:
            continue
        uses = [u for u in p.traditional_uses_bd if match_keys(u.ailment) & keys]
        if uses:
            hits.append((not _has_apb(p), p.scientific_name, TraditionalHit(
                p.id, p.scientific_name, next(iter(p.names_bangla), None),
                tuple(dict.fromkeys(u.ailment for u in uses)), uses[0].source.raw_text_ref)))
    return [h for *_, h in sorted(hits, key=lambda x: x[:2])]


def _has_apb(p: Plant) -> bool:
    return any(s.source_id.startswith("APB_BD") for s in p.sources)


def retrieve(kb: KnowledgeBase, disease_ids: tuple[str, ...], *, hazardous: frozenset[str],
             max_bd: int = 8, max_other: int = 5, max_traditional: int = 8) -> Retrieval:
    """Collect and rank the KB's entries for one disease group. `hazardous` comes from
    `hazardous_plants` (computed once at start-up)."""
    formulation_ids = dict.fromkeys(f for i in disease_ids for f in kb.by_disease.get(i, ()))
    bd: list[Retrieved] = []
    other: list[Retrieved] = []
    for fid in formulation_ids:
        r = _retrieved(kb, kb.formulations[fid], disease_ids)
        (bd if r.suitability.recommendable else other).append(r)
    bd.sort(key=_rank)
    other.sort(key=_rank)
    traditional = _traditional(kb, disease_ids, hazardous)
    return Retrieval(disease_ids, tuple(bd[:max_bd]), tuple(other[:max_other]),
                     tuple(traditional[:max_traditional]), len(bd), len(other), len(traditional))

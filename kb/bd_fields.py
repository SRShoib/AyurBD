"""Bangladesh fields and the Bangladesh suitability score (computed, never set by hand).

Rules from `docs/KB_SCHEMA.md`:
| rule                                                                        | points |
| listed in BD_TG or BD_EDL, or its main plants are in APB_BD                 | +3     |
| plants_found_in_bd >= 0.8                                                   | +2     |
| has a Bangla name                                                           | +1     |
| only Indian sources -> shown "for information", never recommended           |        |

"Listed in APB_BD" counts too (the schema's `in_bd_official` includes APB_BD): a formulation
named in an APB monograph's "Formulations" section is cited with that APB page by normalize.
"Main plants are in APB_BD": more than half of the ingredients linked to a Plant have an APB
monograph. Every score comes with the list of rules that fired.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from kb.schema import BD_OFFICIAL_SOURCES, Formulation, Plant, SourceRef, source_origin

APB_SOURCES = frozenset({"APB_BD_V4", "APB_BD_V5"})
BD_FOUND_THRESHOLD = 0.8


def in_bd_official(sources: list[SourceRef]) -> bool:
    """True if any source is BD_TG, BD_EDL or APB_BD."""
    return any(s.source_id in BD_OFFICIAL_SOURCES for s in sources)


def plant_found_in_bangladesh(plant: Plant) -> bool | None:
    """True if the plant is listed in MPBD or APB_BD; None if neither says so."""
    ids = plant.source_ids
    return True if ids & ({"MPBD"} | APB_SOURCES) else plant.found_in_bangladesh


def plants_found_in_bd(f: Formulation, plants: dict[str, Plant]) -> float:
    """Fraction of all ingredients whose linked plant is found in Bangladesh (0.0 if none).

    The denominator is every ingredient, linked or not, as the schema defines it; unlinked
    ingredients (minerals, unresolved names) therefore lower the fraction.
    """
    if not f.ingredients:
        return 0.0
    found = sum(1 for i in f.ingredients
                if i.plant_id and i.plant_id in plants and plants[i.plant_id].found_in_bangladesh)
    return round(found / len(f.ingredients), 4)


def main_plants_in_apb(f: Formulation, plants: dict[str, Plant]) -> bool:
    """More than half of the plant-linked ingredients have an APB_BD monograph."""
    linked = [plants[i.plant_id] for i in f.ingredients if i.plant_id and i.plant_id in plants]
    if not linked:
        return False
    in_apb = sum(1 for p in linked if p.source_ids & APB_SOURCES)
    return in_apb * 2 > len(linked)


@dataclass
class Suitability:
    """Bangladesh suitability of one formulation, with the rules that fired."""

    score: int
    rules: list[str] = field(default_factory=list)
    recommendable: bool = False
    label: str = "for information"


def bd_entry_for(f: Formulation, disease_id: str) -> bool:
    """True if a Bangladeshi official source gives this formulation for this disease (a dose,
    anupana or contraindication entry of BD_TG / BD_EDL / APB_BD with that `disease_id`)."""
    return any(st.source_id in BD_OFFICIAL_SOURCES and st.disease_id == disease_id
               for st in [*f.dose, *f.anupana, *f.contraindications])


def suitability(f: Formulation, plants: dict[str, Plant], *, disease_id: str) -> Suitability:
    """Score a formulation for Bangladesh and explain why, for one queried disease.

    The score is about the formulation; the label is about its use for `disease_id` (safety
    review 2026-11-30): it is a "Bangladesh recommendation" only if an official Bangladeshi
    source lists it FOR THAT DISEASE. A formulation that BD_TG lists only for other diseases
    is "for information" here (e.g. a BD_TG hepatitis drug asked about for obesity)."""
    s = Suitability(score=0)
    ids = f.source_ids
    listed = sorted(ids & {"BD_TG", "BD_EDL"})
    apb = sorted(ids & APB_SOURCES)
    if listed:
        s.score += 3
        s.rules.append(f"+3 listed in {', '.join(listed)}")
    elif apb:
        s.score += 3
        s.rules.append(f"+3 listed in {', '.join(apb)}")
    elif main_plants_in_apb(f, plants):
        s.score += 3
        s.rules.append("+3 main plants are in APB_BD")
    if f.plants_found_in_bd >= BD_FOUND_THRESHOLD:
        s.score += 2
        s.rules.append(f"+2 plants found in Bangladesh ({f.plants_found_in_bd:.0%} of ingredients)")
    if f.has_bangla_name:
        s.score += 1
        s.rules.append("+1 has a Bangla name")
    bangladeshi = any(source_origin(i) == "bangladesh" for i in ids)
    if bd_entry_for(f, disease_id):
        s.recommendable, s.label = True, "Bangladesh recommendation"
    elif f.in_bd_official:
        s.rules.append("Bangladeshi official sources list it, but not for this disease: "
                       "for information")
    elif not bangladeshi:
        s.rules.append("only Indian sources: for information, not recommended")
    return s


def apply_bd_fields(formulations: list[Formulation], plants: dict[str, Plant]
                    ) -> list[Formulation]:
    """Return copies of the formulations with `in_bd_official` and `plants_found_in_bd` set."""
    out = []
    for f in formulations:
        data = f.model_dump()
        data["in_bd_official"] = in_bd_official(f.sources)
        data["plants_found_in_bd"] = plants_found_in_bd(f, plants)
        out.append(Formulation.model_validate(data))
    return out

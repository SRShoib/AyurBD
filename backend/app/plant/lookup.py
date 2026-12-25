"""What the knowledge base says about a plant, for the pages that take no patient details.

These pages never carry a dose, an anupana or a posology: names lose the amounts printed in them,
and listed uses are free of amounts too. A listed use that names a condition needing a doctor is
left out (the query red flags and `kb/safety/plant_use_flags.yaml`), and a plant on the hazard
list shows a warning instead of its uses.

    python -m backend.app.plant.lookup    # every use as shown or hidden, for the researcher
"""

from __future__ import annotations

import re
from pathlib import Path

import yaml
from pydantic import BaseModel

from backend.app.rag import safety as S
from backend.app.rag.models import Lang
from backend.app.rag.retrieve import hazardous_plants
from kb.safety.contents import mineral_text
from kb.safety.dose_display import (
    HEAVY_METAL_WARNING,
    METAL_DURATION_WARNING,
    MINERAL_WARNING,
    PRACTITIONER_ONLY_MESSAGE,
    citation,
    hide_amounts,
    localise,
)
from kb.safety.hazards import find_hazards, load_hazards
from kb.safety.red_flags import load_red_flags, match_red_flags
from kb.schema import Formulation, Plant, source_origin
from kb.store import KnowledgeBase, load_kb

USE_FLAGS_PATH = Path("kb/safety/plant_use_flags.yaml")
REPORT_PATH = Path("data/processed/kb/reports/plant_uses.md")  # quotes sources: not in git

#: Bangla of this block checked by the researcher, 2026-12-20. A label speaks of the
#: preparation: its ingredient list may come from another source than the one that lists it.
LABELS = {
    "bd_official": ("Preparation listed by a Bangladeshi official source",
                    "প্রস্তুতিটি বাংলাদেশের সরকারি সূত্রে তালিকাভুক্ত"),
    "bd": ("Preparation listed by a Bangladeshi source",
           "প্রস্তুতিটি বাংলাদেশি সূত্রে তালিকাভুক্ত"),
    "india": ("Indian source: for information only, not the Bangladesh recommendation",
              "ভারতীয় সূত্র: কেবল তথ্যের জন্য, বাংলাদেশের সুপারিশ নয়"),
}
_ORDER = {"bd_official": 0, "bd": 1, "india": 2}
TOXIC_WARNING = {
    "en": "This plant is on the list of toxic plants. Do not take it on your own.",
    "bn": "এই উদ্ভিদটি বিষাক্ত উদ্ভিদের তালিকায় আছে। নিজে থেকে এটি খাবেন না।",
}
WITHHELD_NOTE = {
    "en": "Some listed uses are not shown. For a serious condition, see a doctor.",
    "bn": "তালিকাভুক্ত কিছু ব্যবহার দেখানো হয়নি। গুরুতর সমস্যায় ডাক্তার দেখান।",
}


#: a shown use that names diabetes or high blood pressure carries the medicine note: the page
#: must not read as a replacement for prescribed medicine (researcher, 2026-12-20; their wording)
MEDICINE_USE = re.compile(r"diabet|madhumeh|glyc(?:a?emi|osuri)|hyper[- ]?tens|blood[- ]pressure",
                          re.IGNORECASE)
MEDICINE_NOTE = {
    "en": "Do not stop your prescribed medicine; ask your doctor.",
    "bn": "আপনার চলমান ওষুধ বন্ধ করবেন না; ডাক্তারের পরামর্শ নিন।",
}


def load_use_flags(path: Path = USE_FLAGS_PATH) -> tuple[re.Pattern[str], frozenset[str]]:
    """The extra pattern of uses to hide, and the species whose uses are all hidden."""
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    stems = "|".join(re.escape(s) for s in data["stems"])
    words = "|".join(re.escape(w) for w in data["words"])
    return (re.compile(rf"{stems}|\b(?:{words})\b", re.IGNORECASE),
            frozenset(n.casefold() for n in data["species"]))


class FormulationRef(BaseModel):
    """A preparation that lists the plant: name and sources only."""

    record_id: str
    name: str
    names: list[str]
    names_bn: list[str] = []
    type: str
    origin: str  # bd_official | bd | india
    label: str
    source_refs: list[str]
    warnings: list[str] = []


class Note(BaseModel):
    """One source's sentence about the plant."""

    text: str
    source_ref: str


class PlantRecord(BaseModel):
    """One plant of the knowledge base."""

    id: str
    scientific_name: str
    family: str | None = None
    names_bn: list[str] = []
    names_sanskrit: list[str] = []
    names_english: list[str] = []
    parts_used: list[str] = []
    found_in_bangladesh: bool | None = None
    warnings: list[str] = []
    therapeutic_uses: list[Note] = []
    traditional_label: str
    traditional_uses: list[Note] = []
    #: empty means "nothing printed in the sources used", never "no contraindication"
    contraindications: list[Note] = []
    #: listed uses not shown because they name a condition that needs a doctor
    uses_withheld: int = 0
    uses_withheld_note: str | None = None
    #: set when a shown use names diabetes or high blood pressure
    medicine_note: str | None = None
    source_refs: list[str]
    formulations: list[FormulationRef] = []
    disclaimer: str


TRADITIONAL_LABEL = {"en": "traditional use in Bangladesh", "bn": "বাংলাদেশে প্রচলিত লোকজ ব্যবহার"}


class PlantLookup:
    """Built once from the knowledge base and the safety files."""

    def __init__(self, kb: KnowledgeBase) -> None:
        self.kb = kb
        self.flags = load_red_flags()
        self.hazards = load_hazards()
        self.hazardous = hazardous_plants(kb, self.hazards)
        self.rules = S.SafetyRules.load(kb.red_flag_diseases(), kb.formulations)
        self.use_pattern, self.hidden_species = load_use_flags()
        self._by_name = {p.scientific_name.casefold(): p for p in kb.plants.values()}
        self._formulations: dict[str, list[Formulation]] = {}
        for f in kb.formulations.values():
            # a metal or mineral name linked to a plant is a linking error ('Loha (Iron)')
            for plant_id in {i.plant_id for i in f.ingredients
                             if i.plant_id and not mineral_text(i.raw_name)}:
                self._formulations.setdefault(plant_id, []).append(f)

    def by_name(self, scientific_name: str) -> Plant | None:
        """The record of a species, if the knowledge base has one."""
        return self._by_name.get(scientific_name.casefold())

    def hazard_warnings(self, scientific_name: str, lang: Lang) -> list[str]:
        """Warnings for a species on the hazard list, with or without a record."""
        plant = self.by_name(scientific_name)
        found = find_hazards(scientific_name, self.hazards)
        listed = bool(found) or scientific_name.casefold() in self.hidden_species
        if not (listed or (plant is not None and plant.id in self.hazardous)):
            return []
        toxic = [TOXIC_WARNING[lang]] if any(h.kind == "toxic" for h in found) else []
        return [*toxic, localise(PRACTITIONER_ONLY_MESSAGE, lang)]

    def needs_doctor(self, text: str) -> bool:
        """True if a listed use may not be shown."""
        return bool(self.use_pattern.search(text)
                    or match_red_flags(text, self.flags, disease=True))

    def formulations(self, plant_id: str, lang: Lang) -> list[FormulationRef]:
        """Preparations with the plant as an ingredient, Bangladeshi official ones first."""
        out = []
        for f in self._formulations.get(plant_id, []):
            if f.in_bd_official:
                origin = "bd_official"
            elif any(source_origin(s.source_id) == "bangladesh" for s in f.sources):
                origin = "bd"
            else:
                origin = "india"
            warnings = []
            if f.heavy_metal:
                warnings += [HEAVY_METAL_WARNING, METAL_DURATION_WARNING]
            if f.toxic or f.practitioner_only:
                warnings.append(PRACTITIONER_ONLY_MESSAGE)
            if self.rules.mineral(f):
                warnings.append(MINERAL_WARNING)
            out.append(FormulationRef(
                record_id=f.id, name=hide_amounts(f.name),
                names=[hide_amounts(n) for n in [f.name, *f.name_variants]],
                names_bn=[hide_amounts(n) for n in f.names_bangla], type=f.type.value,
                origin=origin, label=LABELS[origin][lang == "bn"],
                source_refs=list(dict.fromkeys(S.reference(s) for s in f.sources)),
                warnings=[localise(w, lang) for w in warnings]))
        return sorted(out, key=lambda r: (_ORDER[r.origin], r.name.casefold()))

    def record(self, plant_id: str, lang: Lang) -> PlantRecord | None:
        """The plant as users may see it; None for an unknown id."""
        p = self.kb.plants.get(plant_id)
        if p is None:
            return None
        warnings = self.hazard_warnings(p.scientific_name, lang)
        uses = [(t.text, citation(t)) for t in p.therapeutic_uses]
        folk: dict[str, str] = {}
        for u in p.traditional_uses_bd:
            folk.setdefault(u.ailment, S.reference(u.source))
        withheld = 0
        shown: list[list[Note]] = []
        for entries in (uses, list(folk.items())):
            kept = []
            for text, ref in entries:
                if warnings or self.needs_doctor(text):
                    withheld += 1
                else:
                    kept.append(Note(text=hide_amounts(text), source_ref=ref))
            shown.append(kept)
        medicine = any(MEDICINE_USE.search(n.text) for kept in shown for n in kept)
        return PlantRecord(
            id=p.id, scientific_name=p.scientific_name, family=p.family,
            names_bn=p.names_bangla, names_sanskrit=p.names_sanskrit,
            names_english=p.names_english, parts_used=p.parts_used,
            found_in_bangladesh=p.found_in_bangladesh, warnings=warnings,
            therapeutic_uses=shown[0], traditional_label=TRADITIONAL_LABEL[lang],
            traditional_uses=shown[1],
            contraindications=[Note(text=hide_amounts(c.text), source_ref=citation(c))
                               for c in p.contraindications],
            uses_withheld=withheld,
            uses_withheld_note=WITHHELD_NOTE[lang] if withheld else None,
            medicine_note=MEDICINE_NOTE[lang] if medicine else None,
            source_refs=list(dict.fromkeys(S.reference(s) for s in p.sources)),
            formulations=self.formulations(p.id, lang), disclaimer=S.DISCLAIMER[lang])


def report(lookup: PlantLookup) -> str:
    """Every listed use as the plant pages treat it. A plant with a hazard warning shows none of
    its uses; a use that needs a doctor is hidden on every page. A traditional use listed for
    several plants counts as shown if at least one page shows it, and names the plants whose page
    does not."""
    plants = sorted(lookup.kb.plants.values(), key=lambda p: p.scientific_name)
    warned = [p.scientific_name for p in plants
              if lookup.hazard_warnings(p.scientific_name, "en")]
    listed_by: dict[str, list[str]] = {}
    for p in plants:
        for u in p.traditional_uses_bd:
            names = listed_by.setdefault(u.ailment.strip().lower(), [])
            if p.scientific_name not in names:
                names.append(p.scientific_name)
    shown, hidden = [], []
    for ailment, names in sorted(listed_by.items()):
        blocked = [n for n in names if n in warned]
        if lookup.needs_doctor(ailment):
            hidden.append(f"- {ailment}")
        elif len(blocked) == len(names):
            hidden.append(f"- {ailment} [hazard warning: {', '.join(blocked)}]")
        else:
            shown.append(f"- {ailment}" + (f" [not on: {', '.join(blocked)}]" if blocked else ""))
    lines = ["# Listed plant uses: shown or hidden", "",
             f"## Plants showing no listed use, hazard warning ({len(warned)})",
             *[f"- {n}" for n in warned], "",
             f"## Traditional uses shown ({len(shown)})", *shown, "",
             f"## Traditional uses hidden ({len(hidden)})", *hidden, "",
             "## Therapeutic-use entries"]
    for p in plants:
        for t in p.therapeutic_uses:
            why = " [hazard warning]" if p.scientific_name in warned else ""
            state = "hidden" if why or lookup.needs_doctor(t.text) else "SHOWN"
            lines.append(f"- {state} {p.scientific_name} {citation(t)}: {t.text}{why}")
    return "\n".join(lines) + "\n"


def main() -> None:
    """Write the report for the researcher's check."""
    lookup = PlantLookup(load_kb())
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(report(lookup), encoding="utf-8")
    print(f"-> {REPORT_PATH}")


if __name__ == "__main__":
    main()

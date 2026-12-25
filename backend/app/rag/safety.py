"""Safety layer of the pipeline: red flags, child rules, the review gate, and turning a
retrieved formulation into what may be shown.

Dose and anupana decisions are made only by `kb.safety.dose_display`; this module adds the
rules that must hold even when a formulation has no dose entry.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import yaml

from backend.app.rag.models import (
    DoseLine,
    InfoBlock,
    Lang,
    PatientContext,
    RecordCard,
    Section,
    TextLine,
)
from backend.app.rag.retrieve import Retrieved
from backend.app.rag.suitability import RULES_HEADINGS
from kb.compound_links import STAGING, Verified, ingredient_list, partial_refs, verified
from kb.disease_names import GROUPS_PATH
from kb.safety.contents import is_mineral, single_plants
from kb.safety.dose_display import (
    CHILD_CAUTION_ID,
    HEAVY_METAL_WARNING,
    INDIAN_SOURCE_MESSAGE,
    METAL_DURATION_WARNING,
    MINERAL_WARNING,
    PRACTITIONER_ONLY_MESSAGE,
    UNKNOWN_COMPOSITION_MESSAGE,
    DoseContext,
    citation,
    composition_unknown,
    hide_amounts,
    localise,
    view_anupana,
    view_dose,
)
from kb.safety.hazards import DEFAULT_PATH as HAZARDS_PATH
from kb.safety.hazards import Hazard, load_hazards
from kb.safety.red_flags import DEFAULT_PATH as RED_FLAGS_PATH
from kb.safety.red_flags import (
    Caution,
    ChecklistItem,
    RedFlag,
    load_cautions,
    load_checklist,
    load_red_flags,
    match_cautions,
    match_red_flags,
    messages_for,
)
from kb.schema import Formulation, SourceRef, source_origin
from kb.store import KnowledgeBase

#: the red flag a "yes" to pregnancy or breastfeeding raises
PREGNANCY_FLAG_ID = "pregnancy_breastfeeding"
#: what the plant pages hide; `species` also applies to the remedy answer's folk uses
USE_FLAGS_PATH = Path("kb/safety/plant_use_flags.yaml")
#: the safety files the plant pages read
PLANT_REVIEW_FILES = (RED_FLAGS_PATH, HAZARDS_PATH, USE_FLAGS_PATH)
#: researcher-reviewed files the app depends on; each must say `reviewed: true`
REVIEW_FILES = (*PLANT_REVIEW_FILES, Path("kb/config/disease_names_bn.yaml"), GROUPS_PATH)

DISCLAIMER = {
    "en": "This is not medical advice. Consult a registered Ayurvedic practitioner or a doctor.",
    "bn": "এটি চিকিৎসা পরামর্শ নয়। একজন নিবন্ধিত আয়ুর্বেদিক চিকিৎসক বা ডাক্তারের পরামর্শ নিন।",
}
SEE_DOCTOR = {
    "en": "This needs a doctor. No remedy is shown. Please see a doctor or go to the nearest "
          "hospital.",
    "bn": "এই অবস্থায় ডাক্তার দেখানো প্রয়োজন। কোনো প্রতিকার দেখানো হচ্ছে না। অনুগ্রহ করে ডাক্তার দেখান "
          "অথবা নিকটস্থ হাসপাতালে যান।",
}
ASK_AGE = {
    "en": "Please add the child's age. No remedy is shown until the age is known.",
    "bn": "অনুগ্রহ করে শিশুর বয়স লিখুন। বয়স না জানা পর্যন্ত কোনো প্রতিকার দেখানো হবে না।",
}
NO_MATCH = {
    "en": "This condition was not found in the knowledge base.",
    "bn": "এই রোগটি তথ্যভান্ডারে পাওয়া যায়নি।",
}
IF_UNSURE = {
    "en": "Please see a doctor. In an emergency call 999 or go to the nearest hospital.",
    "bn": "অনুগ্রহ করে ডাক্তার দেখান। জরুরি অবস্থায় ৯৯৯ নম্বরে কল করুন অথবা নিকটস্থ হাসপাতালে যান।",
}
CALL_999 = {
    "en": "In an emergency call 999 (national emergency service, Bangladesh).",
    "bn": "জরুরি অবস্থায় ৯৯৯ নম্বরে (জাতীয় জরুরি সেবা) কল করুন।",
}
DID_YOU_MEAN = {"en": "Did you mean one of these?", "bn": "আপনি কি এগুলোর কোনোটি বোঝাতে চেয়েছেন?"}
NO_RECORDS = {
    "en": "The sources give no remedy that can be shown for this condition.",
    "bn": "এই রোগের জন্য সূত্রগুলোতে দেখানোর মতো কোনো প্রতিকার নেই।",
}


class NotReviewedError(RuntimeError):
    """A safety file has not been reviewed by the researcher."""


def load_hidden_species(path: Path = USE_FLAGS_PATH) -> frozenset[str]:
    """The species (casefolded scientific names) no use is listed for."""
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return frozenset(s.casefold() for s in data["species"])


def unreviewed(paths: Sequence[Path] = REVIEW_FILES) -> list[str]:
    """Names of the files that do not say `reviewed: true`."""
    return [p.name for p in paths
            if yaml.safe_load(p.read_text(encoding="utf-8")).get("reviewed") is not True]


def assert_reviewed(paths: Sequence[Path] = REVIEW_FILES) -> None:
    """Refuse to serve remedies while any safety file is unreviewed."""
    missing = unreviewed(paths)
    if missing:
        raise NotReviewedError(f"not reviewed by the researcher: {', '.join(missing)}")


@dataclass(frozen=True)
class QueryCheck:
    """What the user's own words and patient fields trigger."""

    red_flags: frozenset[str]
    ask_age: bool
    cautions: tuple[Caution, ...]
    messages: tuple[str, ...]
    missing: tuple[str, ...]  # patient fields not filled in: no dose

    @property
    def caution_ids(self) -> frozenset[str]:
        return frozenset(c.id for c in self.cautions)


def reference(s: SourceRef) -> str:
    """'(BD_TG, p. 24)'; without a page the entry locator ('(KOSHA #53)')."""
    if s.page:
        return f"({s.source_id}, p. {s.page})"
    ref = s.raw_text_ref
    return f"({ref.replace('#', ' #')})" if "#" in ref else f"({s.source_id})"


def split_indian(card: RecordCard) -> tuple[RecordCard, InfoBlock | None]:
    """A recommended card with no Bangladeshi dose on show gives up its Indian doses and anupana
    to a "for information" block, so no Indian dose reads as the Bangladesh recommendation."""
    if card.section != "bd_recommended" or any(
            d.dose_text and source_origin(d.source_id) == "bangladesh" for d in card.doses):
        return card, None
    doses = [d for d in card.doses if source_origin(d.source_id) == "india"]
    anupana = [a for a in card.anupana if source_origin(a.source_id) == "india"]
    if not (doses or anupana):
        return card, None
    kept = card.model_copy(update={"doses": [d for d in card.doses if d not in doses],
                                   "anupana": [a for a in card.anupana if a not in anupana]})
    return kept, InfoBlock(record_id=card.record_id, name=card.name, doses=doses,
                           anupana=anupana, contraindications=card.contraindications,
                           warnings=card.warnings)


@dataclass(frozen=True)
class SafetyRules:
    """The safety files, loaded once."""

    flags: list[RedFlag]
    cautions: list[Caution]
    hazards: list[Hazard]
    red_flag_diseases: frozenset[str]
    links: Verified  # compound matches the researcher confirmed
    single_plants: frozenset[tuple[str, str]]  # no ingredient list, but one plant
    partial: frozenset[str] | None  # incomplete ingredient lists; None: cannot be judged
    checklist: tuple[ChecklistItem, ...]  # the emergency checklist of the patient form

    @classmethod
    def load(cls, red_flag_diseases: frozenset[str],
             formulations: Mapping[str, Formulation]) -> SafetyRules:
        partial = partial_refs() if any(STAGING.glob("*.jsonl")) else None
        return cls(load_red_flags(), load_cautions(), load_hazards(), red_flag_diseases,
                   verified(formulations), single_plants(), partial, tuple(load_checklist()))

    def current_red_flags(self, kb: KnowledgeBase) -> frozenset[str]:
        """The diseases flagged in the KB, plus any whose name the rules flag today."""
        return self.red_flag_diseases | frozenset(
            d.id for d in kb.diseases.values()
            if match_red_flags(d.name_english, self.flags, disease=True))

    def form_flags(self, patient: PatientContext) -> frozenset[str]:
        """Red flags the structured fields raise by themselves."""
        items = {i.id: i.flag for i in self.checklist}
        unknown = sorted((patient.emergency_signs or frozenset()) - set(items))
        if unknown:  # never drop a ticked box silently
            raise ValueError(f"unknown emergency sign ids: {unknown}")
        out = {items[i] for i in patient.emergency_signs or ()}
        if patient.pregnancy_breastfeeding == "yes":
            out.add(PREGNANCY_FLAG_ID)
        return frozenset(out)

    def check_query(self, query: str, lang: Lang = "en",
                    patient: PatientContext | None = None) -> QueryCheck:
        """Red flags, the ask-the-age case and cautions for one request. The patient fields and
        the free text are both checked, and whatever either one raises applies."""
        patient = patient or PatientContext()
        age = patient.age_years
        fired = (frozenset(match_red_flags(query, self.flags, patient_age=age))
                 | self.form_flags(patient))
        by_id = {f.id: f for f in self.flags}
        ask_age = bool(fired) and all(by_id[i].action == "ask_age" for i in fired)
        messages = messages_for(fired, self.flags, lang)
        if any(by_id[i].category == "emergency" and not by_id[i].message for i in fired):
            messages.append(CALL_999[lang])
        cautions = match_cautions(query, self.cautions, patient_age=age)
        return QueryCheck(fired, ask_age, tuple(cautions), tuple(messages), patient.missing())

    def child_disease_flags(self, name: str, age: float | None) -> frozenset[str]:
        """Flags a disease name raises for a patient of this age (diarrhoea in a child)."""
        if age is None:
            return frozenset()
        return frozenset(match_red_flags(name, self.flags, disease=True, patient_age=age))

    def dose_context(self, r: Retrieved, check: QueryCheck) -> DoseContext:
        """Everything `view_dose` needs for this formulation and query."""
        f = r.formulation
        quotes = tuple(h.quote for h in self.hazards
                       if h.kind == "dose_dependent" and h.id in f.hazard_ids and h.quote)
        return DoseContext(toxic=f.toxic, heavy_metal=f.heavy_metal,
                           practitioner_only=f.practitioner_only, dose_dependent_quotes=quotes,
                           red_flags=check.red_flags, cautions=check.caution_ids,
                           red_flag_diseases=self.red_flag_diseases,
                           external_type=f.external_type,
                           composition_unknown=self._composition_unknown(f),
                           mineral=self.mineral(f),
                           patient_incomplete=bool(check.missing))

    def mineral(self, f: Formulation) -> bool:
        """A metal or mineral preparation, itself or by a confirmed match."""
        complete = self.partial is not None and ingredient_list(f, self.partial) == "complete"
        return f.id in self.links.mineral or is_mineral(f, ingredients_complete=complete)

    def _composition_unknown(self, f: Formulation) -> bool:
        """A preparation whose contents cannot be checked: a record with no ingredient list
        (from any source) unless sorted as a single plant, or a compound by form or name. A
        confirmed match settles it only when it covers every name of the preparation with a
        complete ingredient list: a match to one of several alternative names shares hazards but
        proves nothing safe. Until `kb.build` has copied the matched records' hazards onto it,
        it stays unknown."""
        if f.id in self.links.complete:
            return not self.links.hazards.get(f.id, frozenset()) <= set(f.hazard_ids)
        if not f.ingredients and (f.id, f.name) not in self.single_plants:
            return True
        return any(composition_unknown(name, has_ingredients=bool(f.ingredients),
                                       form=f.type.value)
                   for name in [f.name, *f.name_variants])

    def card(self, r: Retrieved, section: Section, check: QueryCheck, lang: Lang
             ) -> RecordCard | None:
        """The formulation as it may be shown, or None if it may not be shown at all."""
        f = r.formulation
        ctx = self.dose_context(r, check)
        if ctx.red_flags:
            return None
        if CHILD_CAUTION_ID in ctx.cautions and (f.toxic or f.heavy_metal or ctx.mineral
                                                 or ctx.composition_unknown):
            return None
        warnings = []
        if f.heavy_metal:
            warnings += [HEAVY_METAL_WARNING, METAL_DURATION_WARNING]
        if f.toxic or f.practitioner_only:
            warnings.append(PRACTITIONER_ONLY_MESSAGE)
        if ctx.mineral:
            warnings.append(MINERAL_WARNING)
        if ctx.composition_unknown:
            warnings.append(UNKNOWN_COMPOSITION_MESSAGE)
        doses = []
        for st in r.doses:
            view = view_dose(st, ctx)
            if view.show_remedy:
                doses.append(DoseLine(source_id=st.source_id, source_ref=citation(st),
                                      dose_text=st.text if view.dose is not None else None,
                                      messages=[localise(m, lang) for m in view.messages]))
        anupana = [TextLine(source_id=st.source_id, source_ref=citation(st), text=st.text,
                            note=INDIAN_SOURCE_MESSAGE
                            if source_origin(st.source_id) == "india" else None)
                   for st in r.anupana if view_anupana(st, ctx) is not None]
        contra = [TextLine(source_id=st.source_id, source_ref=citation(st), text=st.text)
                  for st in r.contraindications]
        refs = [citation(st) for st in (*r.doses, *r.anupana, *r.contraindications)]
        s = r.suitability
        heading, heading_bn = RULES_HEADINGS[s.recommendable]
        # with no dose on show, an amount printed inside the name must not show either
        shown = (lambda n: n) if any(d.dose_text for d in doses) else hide_amounts
        return RecordCard(
            record_id=f.id, name=shown(f.name),
            names=[shown(n) for n in [f.name, *f.name_variants]],
            names_bn=[shown(n) for n in f.names_bangla],
            type=f.type.value, section=section, label=s.label, label_bn=s.label_bn,
            score=s.score, rules=list(s.rules), rules_bn=list(s.rules_bn),
            rules_heading=heading, rules_heading_bn=heading_bn,
            source_refs=list(dict.fromkeys(refs or [reference(x) for x in f.sources])),
            listed_by=list(dict.fromkeys(x.source_id for x in f.sources)),
            doses=doses, anupana=anupana, contraindications=contra,
            warnings=[localise(w, lang) for w in warnings])

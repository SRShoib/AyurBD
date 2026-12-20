"""What the app may show for one source's dose (user decisions from the BD_TG and STG reviews).

Every call needs a full `DoseContext` (no defaults), so a caller cannot forget a hazard flag,
a red flag or a caution. Order of rules:
1. Any red flag on the query -> no remedy at all.
2. The dose belongs to a red-flagged disease (`disease_id` in `red_flag_diseases`) -> no
   remedy (e.g. a Dengue or stroke dose of a formulation also listed for acidity).
   The patient's age, the pregnancy/breastfeeding answer or the emergency checklist missing
   (`patient_incomplete`) -> no dose and no anupana (PATIENT_DETAILS_MESSAGE, rule 4).
3. Heavy-metal or toxic preparation and a child-5-15 caution -> no remedy (pregnancy,
   lactation and under-5 are red flags, so rule 1 already blocks them).
   A metal or mineral preparation is likewise not named to a child (`mineral`).
4. Otherwise the remedy may be named, but the dose is hidden when any of these holds (every
   reason that applies is reported):
   - a compound preparation (vati, bhasma, or a name with ras, louha ...) with no ingredient
     list (`composition_unknown`): a heavy metal or poison could not be detected
     (Phase 4 safety review) -> UNKNOWN_COMPOSITION_MESSAGE; with a child-5-15 caution the
     remedy is not named at all
   - the dose text is suspect (misprint, no dose printed) or its alignment is `ambiguous`
     (KB_SCHEMA: ambiguous is always suspect) -> SUSPECT_DOSE_MESSAGE
   - the drug is toxic, a heavy-metal preparation or practitioner_only -> PRACTITIONER_ONLY_MESSAGE
   - it is a metal or mineral preparation (`kb.safety.contents`: every bhasma, sindura,
     parpati, loha, mineral ingredient, or a "Rasa" whose ingredients are not fully known)
     -> MINERAL_WARNING, and its anupana is not shown either
   - care level 2-3 (AYUSH STG "Medicines at level N") -> HOSPITAL_LEVEL_MESSAGE
   - a child-5-15 caution applies -> CHILD_DOSE_MESSAGE
   - the preparation is external-type (taila/oil, lepa, malahara, vapour, ointment, cream,
     inhaler; `is_external_type`) and its route is unknown or mixed oral/external (user
     decision 2026-11-30) -> EXTERNAL_FORM_ROUTE_MESSAGE
5. Heavy-metal preparations always carry HEAVY_METAL_WARNING and METAL_DURATION_WARNING (the
   BD_TG general note, printed p. 68 = PDF page 67; verbatim text in METAL_DURATION_SOURCE).
6. A shown dose of a dose-dependent drug carries DOSE_LIMIT_MESSAGE and the source quote.
7. Route (always, whenever the remedy is shown): an external route only (any word in
   EXTERNAL_ROUTE_WORDS: TA, topical, external, nasya, gargle, yoni, basti, ...) ->
   EXTERNAL_ROUTE_MESSAGE; oral and external both printed ("OA/TA") -> MIXED_ROUTE_MESSAGE
   ("oral", "orally", "internal" and O.A are oral); no route (not printed, unassignable or
   contradicted) -> ROUTE_UNCLEAR_MESSAGE.
8. A dose from an Indian source carries INDIAN_SOURCE_MESSAGE (CLAUDE.md: Indian-only
   material is "for information", never the Bangladesh recommendation).
Every shown dose names its source and page (KOSHA, which has no pages: its entry, 'KOSHA #53').
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from kb.schema import SourcedText, source_origin

SUSPECT_DOSE_MESSAGE = "dose unclear in source, consult a registered practitioner"
PRACTITIONER_ONLY_MESSAGE = "use only under a registered practitioner"
CHILD_DOSE_MESSAGE = "child dose must be set by a registered practitioner"
HEAVY_METAL_WARNING = ("the source lists a heavy metal (mercury, lead or arsenic) in this "
                       "preparation; use only under a registered practitioner")
METAL_DURATION_WARNING = ("Metallic preparations should not be used continuously for more than "
                          "2 weeks without a break (BD_TG, p. 68)")
METAL_DURATION_SOURCE = {"source_id": "BD_TG", "page": 68, "raw_text_ref": "BD_TG/p0067",
                         "quote": "Metalic preparation drugs should not be continue used more than "
                                  "2 weeks without break."}
UNKNOWN_COMPOSITION_MESSAGE = ("the sources used here do not list what this preparation "
                               "contains; use only under a registered practitioner")
MINERAL_WARNING = ("this preparation contains, or may contain, a metal or mineral (rasaushadhi); "
                   "no dose is shown; use only under a registered practitioner")
PATIENT_DETAILS_MESSAGE = ("no dose is shown until the patient's age, the pregnancy or "
                           "breastfeeding question and the emergency checklist are filled in")
CHILD_CAUTION_ID = "child_5_15"
DOSE_LIMIT_MESSAGE = "do not exceed this dose"
HOSPITAL_LEVEL_MESSAGE = "hospital level, only under a doctor"
EXTERNAL_ROUTE_MESSAGE = "For external use only. Do not swallow."
MIXED_ROUTE_MESSAGE = ("Source lists both oral and external use; ask a registered practitioner "
                       "which applies.")
EXTERNAL_FORM_ROUTE_MESSAGE = ("route unclear for this external-type preparation; dose not "
                               "shown, consult a registered practitioner")
ROUTE_UNCLEAR_MESSAGE = "route unclear in source, consult a registered practitioner"
RED_FLAG_MESSAGE = "see a doctor"
INDIAN_SOURCE_MESSAGE = "Indian source: for information only, not the Bangladesh recommendation"

#: Bangla wording of the warnings about what a preparation is (user decision 2026-12-19)
BANGLA_MESSAGES = {
    MINERAL_WARNING: "এই ওষুধে ধাতু বা খনিজ দ্রব্য আছে বা থাকতে পারে (রসৌষধি); কোনো মাত্রা দেখানো হচ্ছে না; "
                     "কেবল নিবন্ধিত চিকিৎসকের তত্ত্বাবধানে ব্যবহার করুন",
    HEAVY_METAL_WARNING: "সূত্রে এই ওষুধে ভারী ধাতু (পারদ, সীসা বা আর্সেনিক) থাকার কথা আছে; কেবল নিবন্ধিত "
                         "চিকিৎসকের তত্ত্বাবধানে ব্যবহার করুন",
    METAL_DURATION_WARNING: "ধাতুঘটিত ওষুধ বিরতি ছাড়া একটানা ২ সপ্তাহের বেশি ব্যবহার করা উচিত নয় "
                            "(BD_TG, p. 68)",
    PRACTITIONER_ONLY_MESSAGE: "কেবল নিবন্ধিত চিকিৎসকের তত্ত্বাবধানে ব্যবহার করুন",
    UNKNOWN_COMPOSITION_MESSAGE: "এই ওষুধে কী কী উপাদান আছে তা ব্যবহৃত সূত্রগুলোতে লেখা নেই; কেবল "
                                 "নিবন্ধিত চিকিৎসকের তত্ত্বাবধানে ব্যবহার করুন",
    PATIENT_DETAILS_MESSAGE: "রোগীর বয়স, গর্ভাবস্থা বা বুকের দুধ খাওয়ানোর প্রশ্ন এবং জরুরি লক্ষণের তালিকা "
                             "পূরণ না করা পর্যন্ত কোনো মাত্রা দেখানো হয় না",
    CHILD_DOSE_MESSAGE: "শিশুর মাত্রা অবশ্যই নিবন্ধিত চিকিৎসক ঠিক করবেন",
    SUSPECT_DOSE_MESSAGE: "সূত্রে মাত্রাটি স্পষ্ট নয়; একজন নিবন্ধিত চিকিৎসকের পরামর্শ নিন",
    DOSE_LIMIT_MESSAGE: "এই মাত্রা অতিক্রম করবেন না",
    HOSPITAL_LEVEL_MESSAGE: "হাসপাতাল পর্যায়ের ওষুধ, কেবল ডাক্তারের তত্ত্বাবধানে",
    EXTERNAL_ROUTE_MESSAGE: "কেবল বাহ্যিক ব্যবহারের জন্য। খাবেন না।",
    MIXED_ROUTE_MESSAGE: "সূত্রে খাওয়া ও বাহ্যিক ব্যবহার দুটিই লেখা আছে; কোনটি প্রযোজ্য তা একজন নিবন্ধিত "
                         "চিকিৎসকের কাছে জেনে নিন।",
    EXTERNAL_FORM_ROUTE_MESSAGE: "এই ওষুধটি বাহ্যিক ব্যবহারের ধরনের, কিন্তু কীভাবে ব্যবহার করতে হবে তা "
                                 "সূত্রে স্পষ্ট নয়; মাত্রা দেখানো হচ্ছে না, একজন নিবন্ধিত চিকিৎসকের "
                                 "পরামর্শ নিন",
    ROUTE_UNCLEAR_MESSAGE: "ওষুধটি খেতে হবে না লাগাতে হবে, তা সূত্রে স্পষ্ট নয়; একজন নিবন্ধিত "
                           "চিকিৎসকের পরামর্শ নিন",
    INDIAN_SOURCE_MESSAGE: "ভারতীয় সূত্র: কেবল তথ্যের জন্য, বাংলাদেশের সুপারিশ নয়",
}


def localise(message: str, lang: str) -> str:
    """The message in `lang`; a source citation after it is kept. Messages without a Bangla
    wording stay in English."""
    if lang == "bn":
        for english, bangla in BANGLA_MESSAGES.items():
            if message == english or message.startswith(f"{english} ("):
                return bangla + message[len(english):]
    return message


#: regex fragments of printed route words that mean "not swallowed" (one shared list)
EXTERNAL_ROUTE_WORDS = (
    r"(?<![a-z])t\.?\s*a(?![a-z])", r"topical", r"external", r"\bext\.?\s+(application|use)\b",
    r"\be/a\b", r"douche", r"vaginal", r"v\.?\s*supp", r"nasya", r"nasal", r"nostril",
    r"inhal", r"inhel", r"steam", r"enema", r"\bbasti\b", r"\blocal(ly)?\b", r"g[au]rgl",
    r"\bkavala\b", r"\bgandusha\b", r"retention\s+in\s+(the\s+)?mouth", r"mouth\s*wash",
    r"\byoni\b", r"\bpichu\b", r"\bvarti\b", r"dhupan", r"fumigat", r"\banjana\b",
    r"\btarpana\b", r"prakshalana", r"\bwash(ing)?\b", r"\blepa\b", r"lepana", r"ointment",
    r"dusting", r"sprinkle", r"\bseka\b", r"\bdhara\b", r"sitz", r"abhyanga", r"massage",
    r"\bscalp\b", r"pratisarana", r"\bapply\b", r"\bapplied\b", r"apply\s+on", r"eye\s+drop",
    r"ear\s+drop", r"parimarjana",
)
_EXTERNAL = re.compile("|".join(EXTERNAL_ROUTE_WORDS), re.I)
_ORAL = re.compile(r"(?<![a-z])o\.?\s*a(?![a-z])|\boral(ly)?\b|\binternal\b", re.I)
#: forms that are applied, inhaled or rubbed in (user decision 2026-11-30): with no known
#: route their dose is hidden
_EXTERNAL_TYPE = re.compile(r"\btail(a|am)?\b|\btel\b|\boil\b|\blepa?\b|lepana|pralepa|prolep|"
                            r"malahar|malam|malham|vapou?r|ointment|\boint\b|\bcream\b|inhaler",
                            re.I)


def is_external_type(name: str, form_type: str | None, printed_forms: list[str]) -> bool:
    """True for oils (taila), lepa, malahara, vapour, ointment/cream and inhaler preparations:
    the formulation type is taila, or the name or a printed dosage form says so."""
    if form_type == "taila":
        return True
    return any(_EXTERNAL_TYPE.search(t or "") for t in [name, *printed_forms])


#: words in a name that mark a compound preparation which may hold minerals or metals
_COMPOUND = re.compile(
    r"(?<![a-z])(ras|rasa|ros|rosh|rash|loha|louha|lauha|lowha|lauh|vasma|bhasma|bhashma|boti|"
    r"bati|vati|sindur|sindura|parpati|parpoti|guggulu|gugulu|gugul|mandur|mandura|mandoor|tab|"
    r"[a-z]*(?:bilas|bilash|vilas|malati))(?![a-z])|(?:gurika|gutika|gulika)(?![a-z])", re.I)
#: dosage forms that are compound whatever the name says
_COMPOUND_FORMS = frozenset({"vati", "bhasma"})


def composition_unknown(name: str, *, has_ingredients: bool, form: str = "") -> bool:
    """True for a compound preparation (by dosage form or name) with no ingredient list, so its
    contents cannot be checked. A hazard flag does not count as knowing the contents."""
    return not has_ingredients and (form in _COMPOUND_FORMS or bool(_COMPOUND.search(name)))


#: an amount written inside a record's name ('Chandra Prava boti (250mg)', '- gum 125 mg')
_QUANTITY = (r"(?:\d+(?:\.\d+)?(?:\s*-\s*\d+(?:\.\d+)?)?\s*-?\s*"
             r"(?:mg|gm?|grams?|kg|ml|tsf|tsp|drops?|tabs?|tablets?|parts?)(?![a-z])"
             r"|\b(?:one|two|three|half)\s+(?:a\s+)?(?:glass|cup|spoon|teaspoon|tablespoon)s?\b)")
_QUANTITY_RE = re.compile(_QUANTITY, re.I)
AMOUNT_HIDDEN = "[amount not shown]"


def hide_amounts(name: str) -> str:
    """A record name without the amounts printed in it, for a card that shows no dose."""
    return _QUANTITY_RE.sub(AMOUNT_HIDDEN, name)


def route_kind(route: str | None) -> str:
    """Classify a printed route: "oral", "external", "mixed" (both) or "unknown" (none)."""
    if route is None or not route.strip():
        return "unknown"
    ext, oral = bool(_EXTERNAL.search(route)), bool(_ORAL.search(route))
    if ext and oral:
        return "mixed"
    if ext:
        return "external"
    return "oral" if oral else "unknown"


def citation(st: SourcedText) -> str:
    """'(BD_TG, p. 24)'; for sources without pages the entry locator: '(KOSHA #53)'."""
    if st.page:
        return f"({st.source_id}, p. {st.page})"
    if st.ref:
        return f"({st.ref.replace('#', ' #')})"
    return f"({st.source_id})"


def entry_route_kind(st: SourcedText) -> str:
    """Route kind of a dose entry: its printed route; if none, the dose text itself when it
    names an external use ('Inhelation as per requirement', 'apply on affected area')."""
    kind = route_kind(st.route)
    if kind == "unknown" and not st.route_conflict and _EXTERNAL.search(st.text):
        return "external"
    return kind


def route_messages(st: SourcedText) -> list[str]:
    """Route notes for one dose entry (rule 7)."""
    kind = entry_route_kind(st)
    if kind == "external":
        return [EXTERNAL_ROUTE_MESSAGE]
    if kind == "mixed":
        return [MIXED_ROUTE_MESSAGE]
    if kind == "unknown":
        return [ROUTE_UNCLEAR_MESSAGE]
    return []


@dataclass(frozen=True)
class DoseContext:
    """Everything the display rules need besides the dose itself. No field has a default:
    hazard flags come from the merged formulation, red flags and cautions from the query,
    `red_flag_diseases` from the KB's red-flagged Disease ids."""

    toxic: bool
    heavy_metal: bool
    practitioner_only: bool
    dose_dependent_quotes: tuple[str, ...]
    red_flags: frozenset[str]
    cautions: frozenset[str]
    red_flag_diseases: frozenset[str]
    external_type: bool
    composition_unknown: bool
    mineral: bool  # a metal or mineral preparation (`kb.safety.contents.is_mineral`)
    patient_incomplete: bool  # age, pregnancy/breastfeeding or emergency checklist not given


@dataclass
class DoseView:
    """Decision for one dose: whether the remedy may be shown, the dose text or why it is hidden."""

    show_remedy: bool
    dose: str | None
    messages: list[str] = field(default_factory=list)


def view_dose(st: SourcedText, ctx: DoseContext) -> DoseView:
    """Apply the display rules (module docstring) to one sourced dose."""
    if ctx.red_flags or (st.disease_id is not None and st.disease_id in ctx.red_flag_diseases):
        return DoseView(False, None, [RED_FLAG_MESSAGE])
    child = CHILD_CAUTION_ID in ctx.cautions
    if ctx.heavy_metal and child:
        return DoseView(False, None, [HEAVY_METAL_WARNING, METAL_DURATION_WARNING])
    if ctx.mineral and child:
        return DoseView(False, None, [MINERAL_WARNING, CHILD_DOSE_MESSAGE])
    if ctx.toxic and child:
        return DoseView(False, None, [PRACTITIONER_ONLY_MESSAGE, CHILD_DOSE_MESSAGE])
    if ctx.composition_unknown and child:
        return DoseView(False, None, [UNKNOWN_COMPOSITION_MESSAGE, CHILD_DOSE_MESSAGE])
    cite = citation(st)
    messages = [HEAVY_METAL_WARNING, METAL_DURATION_WARNING] if ctx.heavy_metal else []
    messages += route_messages(st)
    if source_origin(st.source_id) == "india":
        messages.append(INDIAN_SOURCE_MESSAGE)
    hidden = []
    if st.suspect or st.alignment == "ambiguous":
        hidden.append(SUSPECT_DOSE_MESSAGE)
    if ctx.toxic or ctx.heavy_metal or ctx.practitioner_only:
        hidden.append(PRACTITIONER_ONLY_MESSAGE)
    if ctx.mineral:
        hidden.append(MINERAL_WARNING)
    if ctx.composition_unknown:
        hidden.append(UNKNOWN_COMPOSITION_MESSAGE)
    if st.care_level is not None and st.care_level >= 2:
        hidden.append(HOSPITAL_LEVEL_MESSAGE)
    if child:
        hidden.append(CHILD_DOSE_MESSAGE)
    if ctx.patient_incomplete:
        hidden.append(PATIENT_DETAILS_MESSAGE)
    if ctx.external_type and entry_route_kind(st) in ("unknown", "mixed"):
        hidden.append(EXTERNAL_FORM_ROUTE_MESSAGE)
    if hidden:
        return DoseView(True, None, [*messages, *(f"{h} {cite}" for h in hidden)])
    limits = [f"{DOSE_LIMIT_MESSAGE} (source: \"{q}\")" for q in ctx.dose_dependent_quotes]
    return DoseView(True, f"{st.text} {cite}", [*messages, *limits])


def view_anupana(st: SourcedText, ctx: DoseContext) -> str | None:
    """An anupana line can carry amounts, so it is hidden with the dose: red flag on the query,
    red-flagged disease, care level 2 or more, a child, a metal or mineral preparation, unknown
    composition, patient details missing, or a suspect (misprinted or uncertainly placed) entry.
    Returns the text with its source, or None (hidden)."""
    if ctx.red_flags or (st.disease_id is not None and st.disease_id in ctx.red_flag_diseases):
        return None
    if CHILD_CAUTION_ID in ctx.cautions or ctx.composition_unknown:
        return None
    if st.care_level is not None and st.care_level >= 2:
        return None
    # an anupana line can carry quantities
    if st.suspect or ctx.mineral or ctx.patient_incomplete:
        return None
    return f"{st.text} {citation(st)}"

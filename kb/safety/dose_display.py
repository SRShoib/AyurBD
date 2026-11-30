"""What the app may show for one source's dose (user decisions from the BD_TG and STG reviews).

Every call needs a full `DoseContext` (no defaults), so a caller cannot forget a hazard flag,
a red flag or a caution. Order of rules:
1. Any red flag on the query -> no remedy at all.
2. The dose belongs to a red-flagged disease (`disease_id` in `red_flag_diseases`) -> no
   remedy (e.g. a Dengue or stroke dose of a formulation also listed for acidity).
3. Heavy-metal or toxic preparation and a child-5-15 caution -> no remedy (pregnancy,
   lactation and under-5 are red flags, so rule 1 already blocks them).
4. Otherwise the remedy may be named, but the dose is hidden when any of these holds (every
   reason that applies is reported):
   - the dose text is suspect (misprint, no dose printed) or its alignment is `ambiguous`
     (KB_SCHEMA: ambiguous is always suspect) -> SUSPECT_DOSE_MESSAGE
   - the drug is toxic, a heavy-metal preparation or practitioner_only -> PRACTITIONER_ONLY_MESSAGE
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
    if ctx.toxic and child:
        return DoseView(False, None, [PRACTITIONER_ONLY_MESSAGE, CHILD_DOSE_MESSAGE])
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
    if st.care_level is not None and st.care_level >= 2:
        hidden.append(HOSPITAL_LEVEL_MESSAGE)
    if child:
        hidden.append(CHILD_DOSE_MESSAGE)
    if ctx.external_type and entry_route_kind(st) in ("unknown", "mixed"):
        hidden.append(EXTERNAL_FORM_ROUTE_MESSAGE)
    if hidden:
        return DoseView(True, None, [*messages, *(f"{h} {cite}" for h in hidden)])
    limits = [f"{DOSE_LIMIT_MESSAGE} (source: \"{q}\")" for q in ctx.dose_dependent_quotes]
    return DoseView(True, f"{st.text} {cite}", [*messages, *limits])


def view_anupana(st: SourcedText, ctx: DoseContext) -> str | None:
    """An anupana entry may be shown only where its dose may be: no red flag on the query, no
    red-flagged disease, care level 1 or none, no child caution with a toxic or heavy-metal
    drug. Returns the text with its source, or None (hidden)."""
    if ctx.red_flags or (st.disease_id is not None and st.disease_id in ctx.red_flag_diseases):
        return None
    if CHILD_CAUTION_ID in ctx.cautions and (ctx.toxic or ctx.heavy_metal):
        return None
    if st.care_level is not None and st.care_level >= 2:
        return None
    return f"{st.text} {citation(st)}"

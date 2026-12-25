"""The structured answer of the remedy pipeline (what the API of Phase 5 will return).

Every dose, anupana and contraindication line comes from one KB entry and names its source.
`overview` and each card's `explanation` are written by code. A language model's text replaces
them only if `show_model_text` is set and it passes the post-check.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Lang = Literal["en", "bn"]
Status = Literal["answer", "no_records", "red_flag", "ask_age", "did_you_mean", "no_match"]
Section = Literal["bd_recommended", "other_source"]
Pregnancy = Literal["yes", "no", "not_applicable"]


class PatientContext(BaseModel):
    """The structured fields the user fills in (Phase 5 form). None means not answered, and then
    no dose is shown. An empty `emergency_signs` means "none of these" was ticked."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    age_years: float | None = Field(default=None, ge=0, le=120)
    pregnancy_breastfeeding: Pregnancy | None = None
    emergency_signs: frozenset[str] | None = None  # ids of `checklist` in red_flags.yaml

    def missing(self) -> tuple[str, ...]:
        """Names of the fields not answered."""
        return tuple(name for name in type(self).model_fields if getattr(self, name) is None)


class DoseLine(BaseModel):
    """One source's dose. `dose_text` is None when the display rules hide it (see messages)."""

    source_id: str
    source_ref: str
    dose_text: str | None
    messages: list[str] = []


class TextLine(BaseModel):
    """One source's anupana or contraindication, verbatim."""

    source_id: str
    source_ref: str
    text: str
    note: str | None = None


class RecordCard(BaseModel):
    """One formulation as shown to the user."""

    record_id: str
    name: str
    names: list[str]  # every accepted name, the canonical one first
    names_bn: list[str] = []
    type: str
    section: Section
    label: str
    label_bn: str
    score: int
    rules: list[str]
    rules_bn: list[str]
    rules_heading: str = ""  # shown over `rules`; says "why recommended" only for a BD one
    rules_heading_bn: str = ""
    source_refs: list[str]
    listed_by: list[str] = []  # source ids that record the formulation
    doses: list[DoseLine] = []
    anupana: list[TextLine] = []
    contraindications: list[TextLine] = []  # empty means "nothing printed", never "none"
    warnings: list[str] = []
    explanation: str | None = None


class InfoBlock(BaseModel):
    """Indian doses and anupana of a Bangladesh-recommended formulation whose Bangladeshi dose
    is not on show. Kept outside the recommendation and shown for information only."""

    record_id: str
    name: str
    doses: list[DoseLine] = []
    anupana: list[TextLine] = []
    contraindications: list[TextLine] = []
    warnings: list[str] = []


class TraditionalCard(BaseModel):
    """A folk use reported in MPBD; not a classical formulation and no dose."""

    plant_id: str
    scientific_name: str
    name_bn: str | None = None
    ailments: list[str]
    source_ref: str
    label: str = "traditional use in Bangladesh"
    label_bn: str = "বাংলাদেশে প্রচলিত লোকজ ব্যবহার"


class DiseaseOption(BaseModel):
    """A disease the query was, or may have been, about."""

    disease_id: str
    name: str
    name_bn: str | None = None
    score: float
    red_flag: bool = False


class LLMInfo(BaseModel):
    """Whether model-written text is in the answer, and why not if it was rejected."""

    used: bool = False
    model: str | None = None
    prompt_version: str | None = None
    rejected: list[str] = []


class RemedyAnswer(BaseModel):
    """One response of the pipeline."""

    # allows fields named model_*: pydantic before 2.10 warns about them
    model_config = ConfigDict(protected_namespaces=())

    status: Status
    lang: Lang
    disease: DiseaseOption | None = None
    options: list[DiseaseOption] = []
    messages: list[str] = []
    #: patient fields still to be filled in before any dose is shown
    missing_fields: list[str] = []
    overview: str | None = None
    recommended: list[RecordCard] = []
    other: list[RecordCard] = []
    for_information: list[InfoBlock] = []
    traditional: list[TraditionalCard] = []
    total_recommended: int = 0
    total_other: int = 0
    llm: LLMInfo = Field(default_factory=LLMInfo)
    #: the model's red-flag check; "unavailable" means only the rules were applied
    model_check: Literal["off", "clear", "flag", "unavailable"] = "off"
    disclaimer: str

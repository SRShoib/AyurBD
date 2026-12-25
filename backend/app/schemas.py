"""Requests and replies of the web API. The remedy reply is the pipeline's `RemedyAnswer` without
the post-check's rejection notes, which can hold a model's text."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from backend.app.rag.models import Lang, PatientContext, Pregnancy, RemedyAnswer

#: hard ceiling of a remedy query; the working limit is `max_query_chars` of the settings
QUERY_CEILING = 5000


class PatientIn(BaseModel):
    """The form's three fields, all about the patient. A field left empty is null, and then no
    dose is shown."""

    model_config = ConfigDict(extra="forbid")

    age_years: int | None = Field(default=None, ge=0, le=120, description="Whole years")
    age_months: int | None = Field(default=None, ge=0, le=11,
                                   description="Months beyond the whole years, 0-11")
    pregnancy_breastfeeding: Pregnancy | None = None
    emergency_signs: list[str] | None = Field(
        default=None, max_length=50,
        description='Ids of the ticked checklist boxes. `[]` only while "none of these" is '
                    "ticked; null while nothing is ticked.")

    def context(self) -> PatientContext:
        """The pipeline's form: age in years, months included (18 months is 1.5)."""
        age = None
        if self.age_years is not None or self.age_months is not None:
            age = (self.age_years or 0) + (self.age_months or 0) / 12
        signs = None if self.emergency_signs is None else frozenset(self.emergency_signs)
        return PatientContext(age_years=age, pregnancy_breastfeeding=self.pregnancy_breastfeeding,
                              emergency_signs=signs)


class RemedyRequest(BaseModel):
    """A disease or complaint, in Bangla or English."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=QUERY_CEILING)
    lang: Lang = "en"
    disease_id: str | None = Field(
        default=None, max_length=20,
        description='The pick from a "did you mean" reply; send the same query and fields again')
    patient: PatientIn = Field(default_factory=PatientIn)


class ChecklistBox(BaseModel):
    """One box of the emergency checklist."""

    id: str
    en: str
    bn: str


class FormInfo(BaseModel):
    """What the remedy form needs before anything is sent."""

    checklist: list[ChecklistBox]
    #: null when no question leaves the server
    privacy_notice: str | None = None
    #: what happens to a plant photo, for the upload form
    photo_privacy_notice: str
    max_query_chars: int


class LLMOut(BaseModel):
    """Whether model-written text is in the answer."""

    used: bool = False
    model: str | None = None
    prompt_version: str | None = None


class RemedyResponse(RemedyAnswer):
    """The pipeline's answer, as users may see it."""

    llm: LLMOut = Field(default_factory=LLMOut)
    privacy_notice: str | None = None

    @classmethod
    def of(cls, answer: RemedyAnswer, privacy_notice: str | None) -> RemedyResponse:
        """Copy `answer`, leaving out `llm.rejected`."""
        data = answer.model_dump(exclude={"llm"})
        llm = answer.llm.model_dump(exclude={"rejected"})
        return cls.model_validate({**data, "llm": llm, "privacy_notice": privacy_notice})

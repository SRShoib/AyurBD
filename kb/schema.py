"""Pydantic models for the knowledge base. `docs/KB_SCHEMA.md` is the contract for this file.

Every record carries `sources`; every dose, anupana and contraindication is a `SourcedText`
that names exactly one source. Doses are never merged across sources.
"""

from __future__ import annotations

import re
from enum import StrEnum
from typing import Annotated, Any, Literal

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    computed_field,
    model_validator,
)

Origin = Literal["bangladesh", "india"]

#: Fixed source ids and their origin. `AYUSH_STG_<topic>` ids are accepted by pattern.
SOURCE_ORIGIN: dict[str, Origin] = {
    "BD_TG": "bangladesh",
    "BD_EDL": "bangladesh",
    "APB_BD_V4": "bangladesh",
    "APB_BD_V5": "bangladesh",
    "MPBD": "bangladesh",
    "KOSHA": "india",
    "GRAYU": "india",
    "AYUSH_STG_2017": "india",
    "AYUSH_STG_metabolic": "india",
    "AFI": "india",
}
#: Bangladeshi official sources (`APB_BD` = either volume).
BD_OFFICIAL_SOURCES: frozenset[str] = frozenset({"BD_TG", "BD_EDL", "APB_BD_V4", "APB_BD_V5"})

_AYUSH_TOPIC = re.compile(r"^AYUSH_STG_[A-Za-z0-9]+$")
_ID_PATTERNS = {
    "P": re.compile(r"^P\d{4,}$"),
    "D": re.compile(r"^D\d{4,}$"),
    "F": re.compile(r"^F\d{4,}$"),
}


def source_origin(source_id: str) -> Origin:
    """Return `bangladesh` or `india` for a source id; raise ValueError for an unknown id."""
    if source_id in SOURCE_ORIGIN:
        return SOURCE_ORIGIN[source_id]
    if _AYUSH_TOPIC.match(source_id):
        return "india"
    raise ValueError(f"unknown source_id {source_id!r}")


def _check_source_id(v: str) -> str:
    source_origin(v)
    return v


def _check_id(prefix: str, v: str) -> str:
    if not _ID_PATTERNS[prefix].match(v):
        raise ValueError(f"id {v!r} must look like {prefix}0001")
    return v


def _nonblank(v: str) -> str:
    v = v.strip()
    if not v:
        raise ValueError("must not be blank")
    return v


SourceId = Annotated[str, AfterValidator(_check_source_id)]
NonBlank = Annotated[str, AfterValidator(_nonblank)]
PlantId = Annotated[str, AfterValidator(lambda v: _check_id("P", v))]
DiseaseId = Annotated[str, AfterValidator(lambda v: _check_id("D", v))]
FormulationId = Annotated[str, AfterValidator(lambda v: _check_id("F", v))]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class SourceRef(_Strict):
    """Where a record or fact came from.

    `page` is the printed page number a reader looks up, or None for sources without pages
    (KOSHA, MPBD, GRAYU). `raw_text_ref` locates the raw text kept for verification, e.g.
    `BD_TG/p0021` (PDF page index), `KOSHA#12`, or an MPBD `source_url`.
    """

    source_id: SourceId
    page: int | None = Field(default=None, ge=1)
    raw_text_ref: NonBlank

    @property
    def origin(self) -> Origin:
        """`bangladesh` or `india`, derived from the source id."""
        return source_origin(self.source_id)


class SourcedText(_Strict):
    """One source's text for a dose, anupana or contraindication. Never merged across sources.

    `alignment="inferred"`: the source prints this value out of line with its drug and it was
    matched by reading order; `"ambiguous"`: legible text copied from the drug's line band,
    but the row it belongs to is uncertain. `suspect=True`: the text looks like a misprint or
    its row is uncertain; it is kept verbatim but must not be shown to users as a dose
    (`kb.safety.dose_display`). `route`: the printed route of administration for this entry
    (None if not printed, not assignable, or contradicted: then `route_conflict` says which).
    `route_basis`: where a route comes from: "source" (printed) or "rule" (derived by the
    researcher rule in `kb/config/route_rules.yaml`, decided_by: researcher); None iff no route.
    `care_level`: the care level of the source table (AYUSH STG "level 1/2/3"), if given.
    `ref`: a locator for sources without pages, e.g. `KOSHA#53` (cited as 'KOSHA #53').
    """

    text: NonBlank
    source_id: SourceId
    page: int | None = Field(default=None, ge=1)
    disease_id: DiseaseId | None = None
    alignment: Literal["as_printed", "inferred", "ambiguous"] = "as_printed"
    suspect: bool = False
    route: str | None = None
    route_basis: Literal["source", "rule"] | None = None
    route_conflict: bool = False
    care_level: int | None = Field(default=None, ge=1, le=4)
    ref: str | None = None

    @model_validator(mode="after")
    def _v_route(self) -> SourcedText:
        if self.route_conflict and self.route is not None:
            raise ValueError("route_conflict=True requires route=None (printed value in raw text)")
        if (self.route is None) != (self.route_basis is None):
            raise ValueError("route_basis must be set exactly when route is set")
        if self.alignment == "ambiguous" and not self.suspect:
            raise ValueError("alignment 'ambiguous' is always suspect (KB_SCHEMA)")
        return self


class Ingredient(_Strict):
    """A formulation ingredient as written in the source, optionally linked to a Plant."""

    plant_id: PlantId | None = None
    raw_name: NonBlank
    part: str | None = None
    quantity: str | None = None
    toxic: bool = False
    heavy_metal: bool = False
    practitioner_only: bool = False
    dose_dependent: bool = False
    hazard_ids: list[str] = []

    @model_validator(mode="after")
    def _v_hazard(self) -> Ingredient:
        flagged = self.toxic or self.heavy_metal or self.practitioner_only or self.dose_dependent
        if flagged != bool(self.hazard_ids):
            raise ValueError("hazard flags must cite hazard_ids from kb/safety/hazards.yaml")
        return self


class TraditionalUse(_Strict):
    """A folk use in Bangladesh (from MPBD), kept apart from classical formulations."""

    ailment: NonBlank
    source: SourceRef


class FormulationType(StrEnum):
    """Dosage-form classes from the schema."""

    churna = "churna"
    vati = "vati"
    kvatha = "kvatha"
    asava = "asava"
    arishta = "arishta"
    taila = "taila"
    ghrita = "ghrita"
    avaleha = "avaleha"
    bhasma = "bhasma"
    other = "other"


class _Record(_Strict):
    sources: list[SourceRef] = Field(min_length=1)

    @property
    def source_ids(self) -> set[str]:
        """The set of source ids this record cites."""
        return {s.source_id for s in self.sources}


class Plant(_Record):
    """A medicinal plant, keyed by its accepted scientific name."""

    id: PlantId
    scientific_name: NonBlank
    family: str | None = None
    names_bangla: list[str] = []
    names_sanskrit: list[str] = []
    names_english: list[str] = []
    parts_used: list[str] = []
    leaf_description: str | None = None
    found_in_bangladesh: bool | None = None
    traditional_uses_bd: list[TraditionalUse] = []
    in_image_model: bool = False
    therapeutic_uses: list[SourcedText] = []
    posology: list[SourcedText] = []
    contraindications: list[SourcedText] = []

    @model_validator(mode="after")
    def _v_sourced(self) -> Plant:
        cited = self.source_ids
        for field in ("therapeutic_uses", "posology", "contraindications"):
            for st in getattr(self, field):
                if st.source_id not in cited:
                    raise ValueError(f"{field} cites {st.source_id}, which is not in sources")
        return self


class Disease(_Record):
    """A disease or condition. `red_flag` diseases get a "see a doctor" answer and no remedy."""

    id: DiseaseId
    name_ayurvedic: str | None = None
    name_english: NonBlank
    names_bangla: list[str] = []
    synonyms: list[str] = []
    mesh_id: str | None = None
    red_flag: bool = False


class Formulation(_Record):
    """A classical or official Ayurvedic formulation with per-source dose and anupana."""

    id: FormulationId
    name: NonBlank
    name_variants: list[str] = []
    names_bangla: list[str] = []
    type: FormulationType = FormulationType.other
    ingredients: list[Ingredient] = []
    indications: list[DiseaseId] = []
    dose: list[SourcedText] = []
    anupana: list[SourcedText] = []
    contraindications: list[SourcedText] = []
    in_bd_official: bool = False
    plants_found_in_bd: float = Field(default=0.0, ge=0.0, le=1.0)
    toxic: bool = False
    heavy_metal: bool = False
    practitioner_only: bool = False
    dose_dependent: bool = False
    hazard_ids: list[str] = []
    #: an oil, lepa, malahara, vapour, ointment/cream or inhaler preparation (computed at build:
    #: `kb.safety.dose_display.is_external_type` on the name, type and printed forms of every
    #: source; with no known route its dose is hidden)
    external_type: bool = False

    @computed_field  # type: ignore[prop-decorator]
    @property
    def has_bangla_name(self) -> bool:
        """True if the formulation has at least one Bangla name (computed, never set by hand)."""
        return bool(self.names_bangla)

    @model_validator(mode="before")
    @classmethod
    def _drop_computed(cls, data: Any) -> Any:
        # Records read back from JSONL carry the computed field; it is recomputed, not trusted.
        if isinstance(data, dict) and "has_bangla_name" in data:
            data = {k: v for k, v in data.items() if k != "has_bangla_name"}
        return data

    @model_validator(mode="after")
    def _v_consistency(self) -> Formulation:
        cited = self.source_ids
        for field in ("dose", "anupana", "contraindications"):
            entries: list[SourcedText] = getattr(self, field)
            for st in entries:
                if st.source_id not in cited:
                    raise ValueError(f"{field} cites {st.source_id}, which is not in sources")
                if st.disease_id is not None and st.disease_id not in self.indications:
                    raise ValueError(f"{field} names {st.disease_id}, which is not an indication")
            keys = [(st.source_id, st.page, st.ref, st.disease_id, st.text) for st in entries]
            if len(keys) != len(set(keys)):
                raise ValueError(f"duplicate {field} entries")
        for flag in ("toxic", "heavy_metal", "practitioner_only", "dose_dependent"):
            if any(getattr(i, flag) for i in self.ingredients) and not getattr(self, flag):
                raise ValueError(f"an ingredient is {flag} but the formulation is not")
            if getattr(self, flag) and not self.hazard_ids:
                raise ValueError(f"{flag}=True needs hazard_ids from kb/safety/hazards.yaml")
        official = bool(cited & BD_OFFICIAL_SOURCES)
        if self.in_bd_official != official:
            raise ValueError(
                f"in_bd_official={self.in_bd_official} but official sources cited: "
                f"{sorted(cited & BD_OFFICIAL_SOURCES)}"
            )
        return self

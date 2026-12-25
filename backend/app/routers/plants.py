"""Feature 2 over HTTP, and the two look-ups. None of these takes patient details, so none of
them returns a dose, an anupana or a posology."""

from __future__ import annotations

import io
import logging
import warnings
from typing import Annotated

from fastapi import APIRouter, File, Form, Path, Query, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from PIL import Image
from pydantic import BaseModel
from starlette.datastructures import UploadFile as FormFile

from backend.app.errors import ApiError, documented
from backend.app.plant.flow import PHOTO_PRIVACY, Status, message
from backend.app.plant.lookup import PlantRecord
from backend.app.rag import safety as S
from backend.app.rag.models import DiseaseOption, Lang
from backend.app.services import Services
from backend.app.settings import Settings

log = logging.getLogger(__name__)
router = APIRouter(prefix="/api")
#: MPO is how Pillow names the multi-picture JPEG of some phone cameras
FORMATS = ("JPEG", "MPO", "PNG", "WEBP")
_CHUNK = 1 << 20


class Candidate(BaseModel):
    """One of the most probable species."""

    species: str
    prob: float
    similarity: float


class ModelVersion(BaseModel):
    """Which model and preprocessing answered."""

    run: str
    backbone: str
    variant: str
    seed: int
    best_epoch: int
    img_size: int
    preprocess_run_key: str


class IdentifyResponse(BaseModel):
    """The reply to one photo. Only `identified` names a species; `unknown_plant` still lists the
    closest species with their probabilities, which are not an identification."""

    status: Status
    message: str | None = None
    species: str | None = None
    top_k: list[Candidate] = []
    #: highest softmax probability, and the lowest that counts as a known plant
    score: float | None = None
    threshold: float | None = None
    score_type: str | None = None
    gate_scores: dict[str, float]
    plant: PlantRecord | None = None
    #: true when a species was named but the knowledge base has no record of it
    no_record: bool = False
    warnings: list[str] = []
    model: ModelVersion
    #: what happens to the photo
    privacy_notice: str
    disclaimer: str


class SearchResponse(BaseModel):
    """Conditions that may be what was typed. No remedy: ask `/api/remedy` for that."""

    matches: list[DiseaseOption]
    #: what to do: the emergency line, and "see a doctor" if the words or a match need one
    messages: list[str]
    disclaimer: str


def _read_image(data: bytes, settings: Settings) -> Image.Image:
    """Decode an upload, checking its type by content and its size."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", Image.DecompressionBombWarning)
        try:
            image = Image.open(io.BytesIO(data))
            if image.format not in FORMATS:
                raise ApiError("unsupported_image")
            width, height = image.size  # from the header, before decoding
            if (width * height > settings.max_megapixels * 1e6
                    or min(width, height) < settings.min_side_px):
                raise ApiError("image_dimensions")
            image.load()
        except ApiError:
            raise
        except (Image.DecompressionBombError, Image.DecompressionBombWarning):
            raise ApiError("image_dimensions") from None
        except Exception:  # not an image, or a broken one
            raise ApiError("unsupported_image") from None
    return image


async def _read_upload(file: UploadFile, settings: Settings) -> bytes:
    limit = int(settings.max_upload_mb * 1024 * 1024)
    data = bytearray()
    while chunk := await file.read(_CHUNK):
        data += chunk
        if len(data) > limit:
            raise ApiError("file_too_large")
    return bytes(data)


def _identify(services: Services, image: Image.Image, lang: Lang) -> IdentifyResponse:
    plants, lookup = services.plants, services.lookup
    assert plants is not None and lookup is not None
    outcome = plants.identify(image)
    prediction = outcome.prediction or {}
    species = prediction.get("species") if outcome.status == "identified" else None
    record, notes = None, []
    if species:
        plant = lookup.by_name(species)
        record = lookup.record(plant.id, lang) if plant else None
        notes = lookup.hazard_warnings(species, lang)
    return IdentifyResponse(
        status=outcome.status, message=message(outcome.status, lang, plants.classes),
        species=species, top_k=prediction.get("top_k", []), score=prediction.get("score"),
        threshold=prediction.get("threshold"), score_type=prediction.get("score_type"),
        gate_scores=outcome.gate_scores, plant=record,
        no_record=bool(species) and record is None, warnings=notes,
        model=ModelVersion(**plants.identifier.info,
                           preprocess_run_key=plants.preprocessor.run_key),
        privacy_notice=PHOTO_PRIVACY[lang], disclaimer=S.DISCLAIMER[lang])


@router.post("/identify", response_model=IdentifyResponse, tags=["plants"],
             summary="Identify a medicinal plant from a leaf photo",
             responses=documented("invalid_request", "too_many_images", "file_too_large",
                                  "unsupported_image", "image_dimensions", "unavailable"))
async def identify(request: Request,
                   file: Annotated[UploadFile, File(description="JPEG, PNG or WebP photo")],
                   lang: Annotated[Lang, Form()] = "en") -> IdentifyResponse:
    """A close photo of one leaf, on a plain background if possible. `status` is `identified`,
    `unknown_plant`, `close_photo` (a whole plant or flower), `not_leaf`, `medical_image` (an
    X-ray or scan: no species is looked for) or `leaf_unclear`.
    One photo per request. Your photo is used only to identify the plant and is never stored."""
    services: Services = request.app.state.services
    if services.plants is None or services.lookup is None:
        raise ApiError("unavailable", disclaimer=S.DISCLAIMER[lang])
    parts = (await request.form()).multi_items()  # already parsed; in memory only
    if sum(isinstance(value, FormFile) for _, value in parts) > 1:
        raise ApiError("too_many_images", disclaimer=S.DISCLAIMER[lang])
    data = await _read_upload(file, services.settings)
    image = _read_image(data, services.settings)
    try:
        return await run_in_threadpool(_identify, services, image, lang)
    except Exception as exc:  # model, mask network or record failure
        log.error("identify failed: %s", type(exc).__name__)
        raise ApiError("unavailable", disclaimer=S.DISCLAIMER[lang]) from None


@router.get("/plants/{plant_id}", response_model=PlantRecord, tags=["plants"],
            summary="One plant of the knowledge base",
            responses=documented("not_found", "invalid_request", "unavailable"))
def plant(request: Request, plant_id: Annotated[str, Path(max_length=20)],
          lang: Lang = "en") -> PlantRecord:
    """Names, listed uses, traditional uses in Bangladesh and the preparations containing the
    plant, each with its source. No dose."""
    services: Services = request.app.state.services
    if services.lookup is None:
        raise ApiError("unavailable", disclaimer=S.DISCLAIMER[lang])
    record = services.lookup.record(plant_id, lang)
    if record is None:
        raise ApiError("not_found")
    return record


@router.get("/diseases/search", response_model=SearchResponse, tags=["diseases"],
            summary="Find a condition by name",
            responses=documented("invalid_request", "unavailable"))
def search(request: Request, q: Annotated[str, Query(min_length=1, max_length=100)],
           lang: Lang = "en") -> SearchResponse:
    """Exact name matches first, then the closest names. `red_flag` marks conditions that get a
    "see a doctor" answer."""
    services: Services = request.app.state.services
    if services.remedy is None:
        raise ApiError("unavailable", disclaimer=S.DISCLAIMER[lang])
    resolver, query = services.remedy.resolver, q.strip()
    if not query:
        raise ApiError("invalid_request")
    try:
        exact = resolver.exact(query)
        near = [c for c in resolver.search(query) if c.score >= resolver.tau_low]
    except Exception as exc:  # embedder or index failure; never log the query
        log.error("search failed: %s", type(exc).__name__)
        raise ApiError("unavailable", disclaimer=S.DISCLAIMER[lang]) from None
    found = {c.disease_id: c for c in reversed([*exact, *near])}  # the first one wins
    ordered = [found[i] for i in dict.fromkeys(c.disease_id for c in [*exact, *near])]
    rules = services.remedy.rules
    matches = [DiseaseOption(disease_id=c.disease_id, name=c.name, name_bn=c.name_bn,
                             score=round(c.score, 4),
                             red_flag=any(i in rules.red_flag_diseases for i in c.disease_ids))
               for c in ordered[:resolver.top_k]]
    check = rules.check_query(query, lang)
    urgent = bool(check.red_flags) and not check.ask_age
    if urgent or any(m.red_flag for m in matches[:len(exact)]):
        number = [] if S.CALL_999[lang] in check.messages else [S.CALL_999[lang]]
        messages = [S.SEE_DOCTOR[lang], *check.messages, *number]
    else:  # a reply that gives no remedy carries the standing emergency line
        messages = [S.IF_UNSURE[lang]]
    return SearchResponse(matches=matches, messages=messages, disclaimer=S.DISCLAIMER[lang])

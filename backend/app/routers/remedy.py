"""Feature 1 over HTTP: the remedy pipeline."""

from __future__ import annotations

import logging
import os

from fastapi import APIRouter, Request

from backend.app.errors import ApiError, documented
from backend.app.plant.flow import PHOTO_PRIVACY
from backend.app.rag import safety as S
from backend.app.rag.models import Lang
from backend.app.schemas import ChecklistBox, FormInfo, RemedyRequest, RemedyResponse
from backend.app.services import Services

log = logging.getLogger(__name__)
router = APIRouter(prefix="/api/remedy", tags=["remedy"])

PROVIDERS = {"openai": "OpenAI"}
#: Bangla checked by the researcher, 2026-12-20
PRIVACY_NOTICE = {
    "en": "Your question is sent to {provider} for a safety check. "
          "Please do not write your name, phone number or address.",
    "bn": "নিরাপত্তা যাচাইয়ের জন্য আপনার প্রশ্নটি {provider}-এর কাছে পাঠানো হয়। "
          "অনুগ্রহ করে নাম, ফোন নম্বর বা ঠিকানা লিখবেন না।",
}


def privacy_notice(services: Services, lang: Lang) -> str | None:
    """Who the question goes to, or None when the model check is off."""
    if services.remedy is None or not services.remedy.red_flag_check:
        return None
    provider = os.environ.get("LLM_PROVIDER", "").lower()
    name = PROVIDERS.get(provider, "an outside AI model provider")
    return PRIVACY_NOTICE[lang].format(provider=name)


def _refused(code: str, lang: Lang) -> ApiError:
    """An error that still says what to do: no answer must not read as nothing to worry about."""
    return ApiError(code, disclaimer=S.DISCLAIMER[lang], emergency=S.IF_UNSURE[lang])


@router.get("/checklist", response_model=FormInfo, summary="Emergency checklist and form limits",
            responses=documented("unavailable"))
def form_info(request: Request, lang: Lang = "en") -> FormInfo:
    """The boxes of the emergency checklist (English and Bangla) and the notice to show before
    a question is sent. "None of these" is a box of the form itself and sends `[]`."""
    services: Services = request.app.state.services
    if services.remedy is None:
        raise _refused("unavailable", lang)
    boxes = [ChecklistBox(id=c.id, en=c.en, bn=c.bn) for c in services.remedy.rules.checklist]
    return FormInfo(checklist=boxes, privacy_notice=privacy_notice(services, lang),
                    photo_privacy_notice=PHOTO_PRIVACY[lang],
                    max_query_chars=services.settings.max_query_chars)


@router.post("", response_model=RemedyResponse, summary="Remedies recorded for a condition",
             responses=documented("invalid_request", "query_too_long", "unknown_sign",
                                  "unavailable"))
def remedy(request: Request, body: RemedyRequest) -> RemedyResponse:
    """Remedies listed by the sources for the condition in `query`, or why none is shown:
    `status` is `answer`, `no_records`, `red_flag`, `ask_age`, `did_you_mean` or `no_match`.

    Every dose, anupana and contraindication names its source and page. No dose is shown until
    all three patient fields are filled in (`missing_fields`). The query is not stored."""
    services: Services = request.app.state.services
    query = body.query.strip()
    if not query:
        raise _refused("invalid_request", body.lang)
    if services.remedy is None:
        raise _refused("unavailable", body.lang)
    known = {c.id for c in services.remedy.rules.checklist}
    if set(body.patient.emergency_signs or []) - known:
        raise _refused("unknown_sign", body.lang)
    try:
        patient = body.patient.context()
    except ValueError:  # e.g. 120 years and 11 months
        raise _refused("invalid_request", body.lang) from None
    if len(query) > services.settings.max_query_chars:
        # a long description of an emergency must not come back as only "too long"
        check = services.remedy.rules.check_query(query, body.lang, patient)
        if not check.red_flags or check.ask_age:
            raise _refused("query_too_long", body.lang)
    try:
        answer = services.remedy.answer(query, body.lang, disease_id=body.disease_id,
                                        patient=patient)
    except Exception as exc:  # embedder, index or KB failure; never log the query
        log.error("remedy failed: %s", type(exc).__name__)
        raise _refused("unavailable", body.lang) from None
    return RemedyResponse.of(answer, privacy_notice(services, body.lang))

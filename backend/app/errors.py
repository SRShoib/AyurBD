"""The one error shape of the API, in English and Bangla:
`{"error": {"code", "message", "message_bn"}}`, plus `disclaimer` and `emergency` on every `/api`
route. A request's own values are never echoed back: a query may hold health details."""

from __future__ import annotations

import logging

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from starlette.exceptions import HTTPException as StarletteHTTPException

from backend.app.rag import safety as S

log = logging.getLogger(__name__)

#: code -> (HTTP status, English, Bangla)
ERRORS: dict[str, tuple[int, str, str]] = {
    "invalid_request": (422, "The request is not valid. Please check the fields.",
                        "অনুরোধটি সঠিক নয়। অনুগ্রহ করে ঘরগুলো পরীক্ষা করুন।"),
    "query_too_long": (422, "The text is too long.", "লেখাটি অনেক বড়।"),
    "unknown_sign": (422, "The form sent an emergency box that does not exist. Reload the page.",
                     "ফর্মটি একটি অজানা জরুরি লক্ষণ পাঠিয়েছে। পাতাটি আবার লোড করুন।"),
    "not_found": (404, "Not found.", "পাওয়া যায়নি।"),
    "method_not_allowed": (405, "This method is not allowed here.",
                           "এই পদ্ধতি এখানে ব্যবহার করা যায় না।"),
    "http_error": (400, "The request could not be processed.",
                   "অনুরোধটি সম্পন্ন করা যায়নি।"),
    "unavailable": (503, "This service is not available right now.",
                    "এই সেবাটি এখন পাওয়া যাচ্ছে না।"),
    # the researcher's wording, 2026-12-21
    "too_many_images": (422, "Please send one leaf photo at a time.",
                        "অনুগ্রহ করে একবারে একটি পাতার ছবি দিন।"),
    "file_too_large": (413, "The image file is too large.", "ছবির ফাইলটি অনেক বড়।"),
    "unsupported_image": (415, "Please send a JPEG, PNG or WebP photo.",
                          "অনুগ্রহ করে JPEG, PNG বা WebP ছবি দিন।"),
    "image_dimensions": (422, "The image is too small or too large to be read.",
                         "ছবিটির মাপ খুব ছোট বা খুব বড়, তাই পড়া যাচ্ছে না।"),
    "internal_error": (500, "Something went wrong. Please try again.",
                       "কিছু একটা সমস্যা হয়েছে। আবার চেষ্টা করুন।"),
}


class ErrorBody(BaseModel):
    """What went wrong."""

    code: str
    message: str
    message_bn: str


class ErrorResponse(BaseModel):
    """Every error of the API."""

    error: ErrorBody
    disclaimer: str | None = None
    emergency: str | None = None


class ApiError(Exception):
    """A handled error: `code` is a key of `ERRORS`."""

    def __init__(self, code: str, *, disclaimer: str | None = None,
                 emergency: str | None = None) -> None:
        super().__init__(code)
        self.code, self.disclaimer, self.emergency = code, disclaimer, emergency


def response(code: str, *, status: int | None = None, disclaimer: str | None = None,
             emergency: str | None = None) -> JSONResponse:
    """The JSON reply for `code`."""
    default, message, message_bn = ERRORS[code]
    body = ErrorResponse(error=ErrorBody(code=code, message=message, message_bn=message_bn),
                         disclaimer=disclaimer, emergency=emergency)
    return JSONResponse(body.model_dump(exclude_none=True), status_code=status or default)


def documented(*codes: str) -> dict[int | str, dict]:
    """The `responses` entry of a route for the errors it can give."""
    out: dict[int | str, dict] = {}
    for code in codes:
        status, message, _ = ERRORS[code]
        out[status] = {"model": ErrorResponse, "description": message}
    return out


def advice(lang: str | None = None) -> dict[str, str]:
    """The disclaimer and the emergency line of an error, in `lang`; in both languages when the
    language of the request is not known (it could not be read)."""
    langs = (lang,) if lang in S.DISCLAIMER else ("en", "bn")
    return {"disclaimer": " ".join(S.DISCLAIMER[x] for x in langs),
            "emergency": " ".join(S.IF_UNSURE[x] for x in langs)}


def _advice(request: Request) -> dict[str, str]:
    """`advice` for a request under `/api`. A route says its language in `request.state.lang`."""
    if not request.url.path.startswith("/api/"):
        return {}
    return advice(getattr(request.state, "lang", None))


def install(app: FastAPI) -> None:
    """Send every error in the shape above."""

    @app.exception_handler(ApiError)
    async def _api(request: Request, exc: ApiError) -> JSONResponse:
        default = _advice(request)
        return response(exc.code, disclaimer=exc.disclaimer or default.get("disclaimer"),
                        emergency=exc.emergency or default.get("emergency"))

    @app.exception_handler(RequestValidationError)
    async def _invalid(request: Request, exc: RequestValidationError) -> JSONResponse:
        return response("invalid_request", **_advice(request))

    @app.exception_handler(StarletteHTTPException)
    async def _http(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        code = {404: "not_found", 405: "method_not_allowed"}.get(exc.status_code, "http_error")
        return response(code, status=exc.status_code, **_advice(request))

    @app.exception_handler(Exception)
    async def _crash(request: Request, exc: Exception) -> JSONResponse:
        log.error("unhandled %s on %s", type(exc).__name__, request.url.path)
        return response("internal_error", **_advice(request))

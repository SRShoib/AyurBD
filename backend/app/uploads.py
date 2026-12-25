"""Keep uploaded photos in memory.

The multipart parser moves a file part over 1 MB to a temporary file on disk. A photo must never
be written to disk (docs/PLAN.md, Phase 5), so its spool limit is raised to the largest request
this app reads at all, and a larger request is refused before it is parsed."""
from __future__ import annotations

from starlette.formparsers import MultiPartParser
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from backend.app import errors

#: a request body may hold a few photos, so that two photos get "one at a time", not "too large"
_PHOTOS = 3
_OVERHEAD = 64 * 1024


def body_limit(max_upload_mb: float) -> int:
    """The largest upload request that is read."""
    return int(_PHOTOS * max_upload_mb * 1024 * 1024) + _OVERHEAD


def keep_in_memory(max_upload_mb: float) -> None:
    """Nothing within the request limit is spooled to disk. Call before the first request."""
    MultiPartParser.spool_max_size = body_limit(max_upload_mb)


class MemoryOnlyUploads:
    """Read the body of an upload request into memory, up to the limit, then hand it on."""

    def __init__(self, app: ASGIApp, path: str, max_upload_mb: float) -> None:
        self.app, self.path, self.limit = app, path, body_limit(max_upload_mb)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["path"] != self.path or scope["method"] != "POST":
            await self.app(scope, receive, send)
            return
        messages: list[Message] = []
        size = 0
        while True:
            message = await receive()
            messages.append(message)
            size += len(message.get("body", b""))
            if size > self.limit:
                refusal = errors.response("file_too_large", **errors.advice())
                await refusal(scope, receive, send)
                return
            if message["type"] != "http.request" or not message.get("more_body"):
                break

        async def replay() -> Message:
            return messages.pop(0) if messages else await receive()

        await self.app(scope, replay, send)

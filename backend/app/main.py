"""The web API.

    uvicorn backend.app.main:app --reload

The models, the knowledge base and the index are loaded once, at start-up. Interactive
documentation is at `/docs`."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.app import errors
from backend.app.routers import health, plants, remedy
from backend.app.services import Services, load_services
from backend.app.settings import Settings, load_settings
from backend.app.uploads import MemoryOnlyUploads, keep_in_memory

DESCRIPTION = """Bangladesh-aware Ayurvedic information: remedies recorded in Bangladeshi and
Indian sources, and identification of medicinal plants from a leaf photo.

**Not medical advice.** Consult a registered Ayurvedic practitioner or a doctor. In an emergency
call 999."""


class HideQuery(logging.Filter):
    """Drop the query string from the server's access log: a searched condition is health data."""

    def filter(self, record: logging.LogRecord) -> bool:
        args = record.args
        if isinstance(args, tuple) and len(args) == 5 and "?" in str(args[2]):
            record.args = (*args[:2], str(args[2]).split("?", 1)[0], *args[3:])
        return True


def create_app(services: Services | None = None, settings: Settings | None = None) -> FastAPI:
    """Build the app. `services` replaces the start-up loading (tests pass fakes)."""
    settings = settings or (services.settings if services else load_settings())

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        logging.getLogger("uvicorn.access").addFilter(HideQuery())
        app.state.services = services or load_services(settings)
        yield

    app = FastAPI(title="Ayurvedic Information System", version="0.1.0",
                  description=DESCRIPTION, lifespan=lifespan)
    keep_in_memory(settings.max_upload_mb)
    # added first, so the CORS headers are also on its refusal
    app.add_middleware(MemoryOnlyUploads, path="/api/identify",
                       max_upload_mb=settings.max_upload_mb)
    app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins,
                       allow_methods=["GET", "POST"], allow_headers=["Content-Type"])
    errors.install(app)
    for module in (remedy, plants, health):
        app.include_router(module.router)
    return app


app = create_app()

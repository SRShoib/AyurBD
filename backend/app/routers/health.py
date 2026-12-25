"""What is loaded and in what state. No paths, keys or user data."""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Request
from pydantic import BaseModel, ConfigDict

from backend.app.plant.gate import frozen_path
from backend.app.rag import safety as S
from backend.app.services import Services

router = APIRouter(tags=["health"])
PLANT_PARTS = ("gate", "preprocessing", "model")


class Health(BaseModel):
    """`ok` only if every part is loaded and matches what was evaluated."""

    # allows fields named model_*: pydantic before 2.10 warns about them
    model_config = ConfigDict(protected_namespaces=())

    status: Literal["ok", "degraded"]
    parts: dict[str, bool]
    #: part -> type of the error that stopped it loading
    failed: dict[str, str]
    kb_fingerprint: str | None = None
    model: dict | None = None
    preprocess_run_key: str | None = None
    #: differences from the training preprocessing (only with the development override)
    preprocess_mismatches: list[str] = []
    gate_frozen: bool
    unreviewed_safety_files: list[str]
    model_red_flag_check: bool


@router.get("/health", response_model=Health, summary="State of the service")
def health(request: Request) -> Health:
    """Which parts are loaded, the versions served and whether the safety files are reviewed."""
    services: Services = request.app.state.services
    plants, remedy = services.plants, services.remedy
    # one plant part may load while another fails: report each as it was
    loaded = {"kb": services.kb is not None, "remedy": remedy is not None,
              "lookup": services.lookup is not None,
              **{part: services.parts.get(part, plants is not None) for part in PLANT_PARTS}}
    unreviewed = S.unreviewed()
    mismatches = list(plants.preprocessor.mismatches) if plants else []
    ok = all(loaded.values()) and not unreviewed and not mismatches
    return Health(
        status="ok" if ok else "degraded", parts=loaded, failed=services.failed,
        kb_fingerprint=services.kb.fingerprint if services.kb else None,
        model=plants.identifier.info if plants else None,
        preprocess_run_key=plants.preprocessor.run_key if plants else None,
        preprocess_mismatches=mismatches,
        gate_frozen=frozen_path(services.settings.gate_config).exists(),
        unreviewed_safety_files=unreviewed,
        model_red_flag_check=bool(remedy and remedy.red_flag_check))

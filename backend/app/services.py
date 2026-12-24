"""Everything the API loads once, at start-up.

A part that cannot be loaded does not stop the others: its endpoints answer 503 and `/health`
says which part is missing and why (the error's type only, no paths or keys)."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, TypeVar

from backend.app.settings import Settings

if TYPE_CHECKING:
    from backend.app.plant.flow import PlantService
    from backend.app.plant.lookup import PlantLookup
    from backend.app.rag.pipeline import RemedyPipeline
    from kb.store import KnowledgeBase

log = logging.getLogger(__name__)
T = TypeVar("T")


@dataclass
class Services:
    """The loaded parts; None means not available."""

    settings: Settings
    kb: KnowledgeBase | None = None
    remedy: RemedyPipeline | None = None
    plants: PlantService | None = None
    lookup: PlantLookup | None = None
    #: plant part -> whether it loaded
    parts: dict[str, bool] = field(default_factory=dict)
    #: part -> type of the error that stopped it loading
    failed: dict[str, str] = field(default_factory=dict)

    def load(self, part: str, loader: Callable[[], T]) -> T | None:
        """Run `loader`; on failure record it under `part` and return None."""
        try:
            return loader()
        except Exception as exc:  # any part may be missing on a given machine
            log.error("%s not loaded: %s: %s", part, type(exc).__name__, exc)
            self.failed[part] = type(exc).__name__
            return None


def load_services(settings: Settings) -> Services:
    """Load the knowledge base, the remedy pipeline and the plant identification path."""
    from backend.app.plant.lookup import PlantLookup
    from backend.app.rag.pipeline import load_pipeline

    services = Services(settings)
    services.remedy = services.load(
        "remedy", lambda: load_pipeline(cache_dir=None, llm_timeout=settings.llm_timeout_s,
                                        llm_max_retries=settings.llm_max_retries))
    services.kb = services.remedy.kb if services.remedy else services.load("kb", _load_kb)
    if services.kb is not None:
        kb = services.kb
        services.lookup = services.load("lookup", lambda: PlantLookup(kb))
    services.plants = _load_plants(services)
    return services


def _load_plants(services: Services) -> PlantService | None:
    """The gate, the preprocessing and the model; identification needs all three."""
    from ayurleaf.inference import PlantIdentifier
    from backend.app.plant.flow import PlantService
    from backend.app.plant.gate import load_gate
    from backend.app.plant.preprocessing import Preprocessor

    s = services.settings
    loaders = {
        "gate": lambda: load_gate(s.gate_config, s.device),
        "preprocessing": lambda: Preprocessor(s.preprocess_config, s.preprocess_meta,
                                              allow_mismatch=s.allow_preprocess_mismatch),
        "model": lambda: PlantIdentifier(s.checkpoint_dir / "best.pt", s.device,
                                         s.checkpoint_dir / s.openset_file),
    }
    loaded = {part: services.load(part, loader) for part, loader in loaders.items()}
    services.parts = {part: value is not None for part, value in loaded.items()}
    if not all(services.parts.values()):
        return None
    return PlantService(loaded["gate"], loaded["preprocessing"], loaded["model"])


def _load_kb() -> KnowledgeBase:
    from kb.store import load_kb

    return load_kb()

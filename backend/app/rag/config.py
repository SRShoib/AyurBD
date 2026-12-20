"""The pipeline settings file (`config.yaml`)."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

CONFIG_PATH = Path(__file__).with_name("config.yaml")


class RagConfig(BaseModel):
    """Validated settings. The model and thresholds stay None until the benchmark has run."""

    model_config = ConfigDict(extra="forbid")

    embedding_model: str | None = None
    tau_high: float | None = None
    tau_low: float | None = None
    top_k: int = Field(default=5, ge=1)
    max_bd: int = Field(default=8, ge=1)
    max_other: int = Field(default=5, ge=0)
    max_traditional: int = Field(default=8, ge=0)
    #: show the model's overview and explanations (else code-written ones). Stays off until a
    #: practitioner has judged a sample: the post-check only blocks listed wordings.
    show_model_text: bool = False
    #: a query goes to a doctor if the rules or the model flag it (needs a model client)
    llm_red_flag_check: bool = True
    #: request settings of the model calls; None leaves the provider's default
    llm_reasoning_effort: str | None = None
    llm_service_tier: str | None = None
    llm_max_output_tokens: int | None = Field(default=None, ge=16)
    llm_max_retries: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def _ordered(self) -> RagConfig:
        if self.tau_high is not None and self.tau_low is not None and self.tau_low > self.tau_high:
            raise ValueError("tau_low must not exceed tau_high")
        return self


def load_config(path: Path = CONFIG_PATH) -> RagConfig:
    """Read and validate the settings."""
    return RagConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))

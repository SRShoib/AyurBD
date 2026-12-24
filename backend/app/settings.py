"""Settings of the web API: `serve.yaml`, overridden by `AYUR_<NAME>` environment variables."""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field

SETTINGS_PATH = Path(__file__).with_name("serve.yaml")
ENV_PREFIX = "AYUR_"


class Settings(BaseModel):
    """Validated settings; see `serve.yaml` for what each one does."""

    model_config = ConfigDict(extra="forbid")

    cors_origins: list[str] = ["http://localhost:3000"]
    max_query_chars: int = Field(default=500, ge=1)
    max_upload_mb: float = Field(default=10, gt=0)
    max_megapixels: float = Field(default=40, gt=0)
    min_side_px: int = Field(default=64, ge=1)

    llm_timeout_s: float = Field(default=10, gt=0)
    llm_max_retries: int = Field(default=1, ge=0)

    checkpoint_dir: Path = Path("runs/final/proto_aug_s1")
    openset_file: str = "openset_softmax.json"
    preprocess_config: Path = Path("ml/configs/preprocess.yaml")
    preprocess_meta: Path = Path("data/processed/preprocessed_meta.json")
    gate_config: Path = Path("backend/app/plant/gate.yaml")
    device: str | None = None
    allow_preprocess_mismatch: bool = False


def load_settings(path: Path = SETTINGS_PATH, env: Mapping[str, str] | None = None) -> Settings:
    """Read `path`, then apply the environment. A list is given as comma-separated values."""
    env = os.environ if env is None else env
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    for name in Settings.model_fields:
        value = env.get(ENV_PREFIX + name.upper())
        if value is None or not value.strip():
            continue
        if name == "cors_origins":
            data[name] = [v.strip() for v in value.split(",") if v.strip()]
        else:
            data[name] = value.strip()
    return Settings.model_validate(data)

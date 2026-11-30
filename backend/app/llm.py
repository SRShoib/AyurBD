"""One interface for every LLM call in the project (KB extraction now, RAG answers in Phase 4).

The provider and model come from the environment (or `.env`): `LLM_PROVIDER` (`openai`),
`LLM_MODEL`, and the provider's key (`OPENAI_API_KEY`). Keys are never hardcoded or logged.

Every call returns output parsed into a pydantic model (structured output), so callers never
parse free text.
"""

from __future__ import annotations

import base64
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Generic, Protocol, TypeVar

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


@dataclass
class LLMResult(Generic[T]):
    """A parsed structured response plus its raw JSON and token usage."""

    parsed: T
    raw_json: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0


class LLMClient(Protocol):
    """Anything that can turn instructions + text/images into a pydantic object."""

    model: str

    def structured(self, *, system: str, schema: type[T], text: str | None = None,
                   images: list[bytes] | None = None) -> LLMResult[T]:
        """Run one structured-output call."""
        ...


class LLMConfigError(RuntimeError):
    """Raised when the LLM provider, model or key is not configured."""


class LLMRefusal(RuntimeError):
    """Raised when the model returns no parsed output (refusal or empty response)."""


def load_dotenv(path: Path | str = ".env") -> None:
    """Set variables from a simple KEY=VALUE `.env` file; existing env vars win."""
    p = Path(path)
    if not p.exists():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def _png_data_url(data: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(data).decode("ascii")


class OpenAIClient:
    """OpenAI Responses API with pydantic structured output."""

    def __init__(self, model: str, client: Any | None = None) -> None:
        if client is None:
            from openai import OpenAI  # imported lazily: tests use a fake client

            client = OpenAI()  # reads OPENAI_API_KEY from the environment
        self.client = client
        self.model = model

    def structured(self, *, system: str, schema: type[T], text: str | None = None,
                   images: list[bytes] | None = None) -> LLMResult[T]:
        """Send instructions, text and PNG images; return the response parsed as `schema`."""
        content: list[dict[str, Any]] = []
        for img in images or []:
            content.append({"type": "input_image", "image_url": _png_data_url(img),
                            "detail": "high"})
        if text:
            content.append({"type": "input_text", "text": text})
        resp = self.client.responses.parse(
            model=self.model,
            instructions=system,
            input=[{"role": "user", "content": content}],
            text_format=schema,
        )
        parsed = resp.output_parsed
        if parsed is None:
            raise LLMRefusal(f"no parsed output from {self.model}")
        usage = getattr(resp, "usage", None)
        return LLMResult(parsed=parsed, raw_json=parsed.model_dump_json(), model=self.model,
                         input_tokens=getattr(usage, "input_tokens", 0) or 0,
                         output_tokens=getattr(usage, "output_tokens", 0) or 0)


def from_env(dotenv: Path | str | None = ".env") -> LLMClient:
    """Build the configured client from `LLM_PROVIDER` and `LLM_MODEL`."""
    if dotenv:
        load_dotenv(dotenv)
    provider = os.environ.get("LLM_PROVIDER", "").lower()
    model = os.environ.get("LLM_MODEL", "")
    if not provider or not model:
        raise LLMConfigError("set LLM_PROVIDER and LLM_MODEL in .env")
    if provider == "openai":
        if not os.environ.get("OPENAI_API_KEY"):
            raise LLMConfigError("set OPENAI_API_KEY in .env")
        return OpenAIClient(model)
    raise LLMConfigError(f"unsupported LLM_PROVIDER {provider!r}")

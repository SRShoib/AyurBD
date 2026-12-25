"""One interface for every LLM call in the project (KB extraction now, RAG answers in Phase 4).

The provider and model come from the environment (or `.env`): `LLM_PROVIDER` (`openai`),
`LLM_MODEL`, and the provider's key (`OPENAI_API_KEY`). Keys are never hardcoded or logged.

Every call returns output parsed into a pydantic model (structured output), so callers never
parse free text.
"""

from __future__ import annotations

import base64
import os
import re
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
    output_tokens: int = 0  # reasoning tokens included
    cached_tokens: int = 0  # part of input_tokens
    cache_write_tokens: int = 0
    reasoning_tokens: int = 0  # part of output_tokens
    served_model: str | None = None
    service_tier: str | None = None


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
    """Raised when the model returns no parsed output (refusal or empty response). `usage` is
    the call's token counts when the provider reported them: a refusal is still billed."""

    def __init__(self, message: str, usage: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.usage = usage


class BudgetExceeded(RuntimeError):
    """The next model call could take the spend over the run's limit."""


def _usage(resp: Any) -> dict[str, Any]:
    """The token counts and serving details of a response, zero where not reported."""
    usage = getattr(resp, "usage", None)

    def count(obj: Any, name: str) -> int:
        return getattr(obj, name, 0) or 0

    read = getattr(usage, "input_tokens_details", None)
    written = getattr(usage, "output_tokens_details", None)
    return {"input_tokens": count(usage, "input_tokens"),
            "output_tokens": count(usage, "output_tokens"),
            "cached_tokens": count(read, "cached_tokens"),
            "cache_write_tokens": count(read, "cache_write_tokens"),
            "reasoning_tokens": count(written, "reasoning_tokens"),
            "served_model": getattr(resp, "model", None),
            "service_tier": getattr(resp, "service_tier", None)}


def _env_value(raw: str) -> str:
    """A quoted value as written between the quotes; else the text up to a ` # comment`."""
    value = raw.strip()
    if value[:1] in ('"', "'") and (end := value.find(value[0], 1)) > 0:
        return value[1:end]
    return re.split(r"\s+#|^#", value)[0].strip()


def load_dotenv(path: Path | str = ".env") -> None:
    """Set variables from a simple KEY=VALUE `.env` file; existing env vars win. An empty value
    sets nothing, so a blank template line cannot hide a filled one further down."""
    p = Path(path)
    if not p.exists():
        return
    for line in p.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        if value := _env_value(value):
            os.environ.setdefault(key.strip(), value)


def _png_data_url(data: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(data).decode("ascii")


class OpenAIClient:
    """OpenAI Responses API with pydantic structured output."""

    def __init__(self, model: str, client: Any | None = None, *,
                 reasoning_effort: str | None = None, service_tier: str | None = None,
                 max_output_tokens: int | None = None,
                 max_retries: int | None = None, timeout: float | None = None) -> None:
        if client is None:
            from openai import OpenAI  # imported lazily: tests use a fake client

            limits = {"max_retries": max_retries, "timeout": timeout}
            # reads OPENAI_API_KEY from the environment
            client = OpenAI(**{k: v for k, v in limits.items() if v is not None})
        self.client = client
        self.model = model
        self.reasoning_effort = reasoning_effort
        self.service_tier = service_tier
        self.max_output_tokens = max_output_tokens

    def structured(self, *, system: str, schema: type[T], text: str | None = None,
                   images: list[bytes] | None = None) -> LLMResult[T]:
        """Send instructions, text and PNG images; return the response parsed as `schema`."""
        content: list[dict[str, Any]] = []
        for img in images or []:
            content.append({"type": "input_image", "image_url": _png_data_url(img),
                            "detail": "high"})
        if text:
            content.append({"type": "input_text", "text": text})
        options: dict[str, Any] = {}
        if self.reasoning_effort:
            options["reasoning"] = {"effort": self.reasoning_effort}
        if self.service_tier:
            options["service_tier"] = self.service_tier
        if self.max_output_tokens:
            options["max_output_tokens"] = self.max_output_tokens
        resp = self.client.responses.parse(
            **options,
            model=self.model,
            instructions=system,
            input=[{"role": "user", "content": content}],
            text_format=schema,
            store=False,  # a query may hold health details: nothing is kept for later retrieval
        )
        parsed = resp.output_parsed
        if parsed is None:
            raise LLMRefusal(f"no parsed output from {self.model}", _usage(resp))
        return LLMResult(parsed=parsed, raw_json=parsed.model_dump_json(), model=self.model,
                         **_usage(resp))


def from_env(dotenv: Path | str | None = ".env", **options: Any) -> LLMClient:
    """Build the configured client from `LLM_PROVIDER` and `LLM_MODEL`; `options` are the
    client's request settings (reasoning effort, service tier, output limit)."""
    if dotenv:
        load_dotenv(dotenv)
    provider = os.environ.get("LLM_PROVIDER", "").lower()
    model = os.environ.get("LLM_MODEL", "")
    if not provider or not model:
        raise LLMConfigError("set LLM_PROVIDER and LLM_MODEL in .env")
    if provider == "openai":
        if not os.environ.get("OPENAI_API_KEY"):
            raise LLMConfigError("set OPENAI_API_KEY in .env")
        return OpenAIClient(model, **options)
    raise LLMConfigError(f"unsupported LLM_PROVIDER {provider!r}")

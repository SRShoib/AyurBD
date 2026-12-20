"""Count what the model calls cost and refuse a call that could cross the spend limit.

`Metered` wraps the model client. Every call is written to a ledger file before the next one is
allowed, so the limit holds across restarts of a stopped run. Answers already in the disk cache
never reach the client and cost nothing. One run at a time: the ledger is read at start only.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from backend.app.llm import BudgetExceeded, LLMClient, LLMRefusal, LLMResult

PRICING_PATH = Path(__file__).with_name("pricing.yaml")
#: tokens allowed for the output schema and message wrapping, above the bytes of the text
OVERHEAD_TOKENS = 3000
TOKEN_FIELDS = ("input_tokens", "cached_tokens", "cache_write_tokens", "output_tokens",
                "reasoning_tokens")


def load_prices(model: str, path: Path = PRICING_PATH) -> dict[str, float]:
    """USD per 1M tokens of `model` (or of the model a dated name belongs to)."""
    models = yaml.safe_load(path.read_text(encoding="utf-8"))["models"]
    for name, prices in models.items():
        if model == name or model.startswith(f"{name}-"):
            return prices
    raise ValueError(f"no price for {model!r} in {path.name}: the spend limit cannot be kept")


def cost_usd(usage: dict[str, Any], prices: dict[str, float]) -> float:
    """Cost of one call. Cached tokens are part of the input, reasoning part of the output; a
    cache write is billed at its own rate."""
    cached, written = usage.get("cached_tokens", 0), usage.get("cache_write_tokens", 0)
    plain = max(usage.get("input_tokens", 0) - cached - written, 0)
    return (plain * prices["input"] + cached * prices["cached_input"]
            + written * prices["cache_write"]
            + usage.get("output_tokens", 0) * prices["output"]) / 1_000_000


def read_ledger(path: Path) -> list[dict]:
    """The calls recorded so far."""
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


class Metered:
    """An `LLMClient` that records every call and stops at `limit_usd`."""

    def __init__(self, inner: LLMClient, *, limit_usd: float, ledger: Path,
                 prices: dict[str, float] | None = None) -> None:
        self.inner, self.limit_usd, self.ledger = inner, limit_usd, ledger
        self.model = inner.model
        self.reasoning_effort = getattr(inner, "reasoning_effort", None)
        self.max_output_tokens = getattr(inner, "max_output_tokens", None)
        if not self.max_output_tokens:
            raise ValueError("a spend limit needs max_output_tokens: a call must have a bound")
        self.prices = prices or load_prices(inner.model)
        self.spent = sum(x["cost_usd"] for x in read_ledger(ledger))
        self.tag = ""  # what the next calls are for, kept in the ledger

    def bound_usd(self, system: str, text: str | None) -> float:
        """The most one call can cost: a token is never shorter than a byte."""
        tokens = len((system + (text or "")).encode("utf-8")) + OVERHEAD_TOKENS
        return (tokens * max(self.prices["input"], self.prices["cache_write"])
                + self.max_output_tokens * self.prices["output"]) / 1_000_000

    def _record(self, usage: dict[str, Any], cost: float, outcome: str) -> None:
        self.spent += cost
        row = {"time": datetime.now().isoformat(timespec="seconds"), "tag": self.tag,
               "model": self.model, "outcome": outcome,
               **{k: usage.get(k, 0) for k in TOKEN_FIELDS},
               "served_model": usage.get("served_model"),
               "service_tier": usage.get("service_tier"), "cost_usd": cost}
        self.ledger.parent.mkdir(parents=True, exist_ok=True)
        with self.ledger.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")

    def structured(self, *, system: str, schema: type, text: str | None = None,
                   images: list[bytes] | None = None) -> LLMResult:
        """Run the call if even its largest possible cost stays within the limit."""
        if images:
            raise ValueError("the spend limit does not price images")
        bound = self.bound_usd(system, text)
        if self.spent + bound > self.limit_usd:
            raise BudgetExceeded(f"spent ${self.spent:.4f}; the next call could cost "
                                 f"${bound:.4f}, over the limit of ${self.limit_usd:.2f}")
        try:
            result = self.inner.structured(system=system, schema=schema, text=text)
        except LLMRefusal as exc:
            self._record(exc.usage or {}, cost_usd(exc.usage, self.prices) if exc.usage
                         else bound, "refused")
            raise
        except BaseException:  # Ctrl+C included
            # it may have been billed: count the most it could have cost
            self._record({}, bound, "failed")
            raise
        usage = {k: getattr(result, k) for k in (*TOKEN_FIELDS, "served_model", "service_tier")}
        self._record(usage, cost_usd(usage, self.prices), "ok")
        return result


def totals(rows: list[dict]) -> dict[str, Any]:
    """Calls, tokens and cost of ledger rows."""
    return {"calls": len(rows), "failed": sum(r["outcome"] == "failed" for r in rows),
            **{k: sum(r[k] for r in rows) for k in TOKEN_FIELDS},
            "cost_usd": sum(r["cost_usd"] for r in rows)}

"""Per-request reservations and usage from Responses completion objects."""

from collections.abc import Sequence
from typing import Any

from pydantic import NonNegativeInt

from openclaw_gym.manifest import Manifest, Record


class Usage(Record):
    input: NonNegativeInt | None = None
    cached: NonNegativeInt | None = None
    output: NonNegativeInt | None = None

    @classmethod
    def observed(cls, response: dict[str, Any] | None) -> "Usage":
        usage = (response or {}).get("usage")
        if not isinstance(usage, dict):
            return cls()

        def count(value: object) -> int | None:
            return value if type(value) is int and value >= 0 else None

        inputs = count(usage.get("input_tokens"))
        outputs = count(usage.get("output_tokens"))
        details = usage.get("input_tokens_details")
        cached = (
            count(details.get("cached_tokens")) if isinstance(details, dict) else None
        )
        if inputs is None or (cached is not None and cached > inputs):
            cached = None
        if (
            inputs is not None
            and outputs is not None
            and "total_tokens" in usage
            and count(usage["total_tokens"]) != inputs + outputs
        ):
            return cls()
        return cls(input=inputs, cached=cached, output=outputs)

    @property
    def total(self) -> int | None:
        if self.input is None or self.output is None:
            return None
        return self.input + self.output


class Turn(Record):
    """A private snapshot. An interrupted request may have no response."""

    request: dict[str, Any]
    requested_ms: NonNegativeInt
    response: dict[str, Any] | None = None
    answered_ms: NonNegativeInt | None = None

    @property
    def usage(self) -> Usage:
        return Usage.observed(self.response)


def accounting(plan: Manifest, turns: Sequence[Turn]) -> dict[str, Any]:
    """Report observed counts, pricing coverage and ceilings independently."""
    prices = plan.usd_per_million
    observations = [turn.usage for turn in turns]
    coverage = {}
    totals: dict[str, int | None] = {}
    for key in ("input", "cached", "output"):
        values = [getattr(item, key) for item in observations]
        known = [value for value in values if value is not None]
        coverage[key] = len(known)
        totals[key] = sum(known) if known and len(known) == len(turns) else None

    estimate = reservation = None
    max_inputs = len(turns) * plan.limits.input_tokens_per_request
    max_outputs = sum(turn.request["max_output_tokens"] for turn in turns)
    if prices is not None:
        reservation = (
            max_inputs * max(prices.input, prices.cached_input)
            + max_outputs * prices.output
        ) / 1_000_000
        inputs, cached, outputs = totals["input"], totals["cached"], totals["output"]
        if inputs is not None and cached is not None and outputs is not None:
            estimate = (
                (inputs - cached) * prices.input
                + cached * prices.cached_input
                + outputs * prices.output
            ) / 1_000_000

    return {
        "requests": len(turns),
        "responses": sum(turn.response is not None for turn in turns),
        "coverage": coverage,
        "tokens": totals,
        "reserved_tokens": max_inputs + max_outputs,
        "observed_estimate_usd": estimate,
        "reservation_usd": reservation,
        "invoice_usd": None,
    }

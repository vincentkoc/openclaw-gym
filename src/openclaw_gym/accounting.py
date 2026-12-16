"""Per-request reservations and usage from Responses completion objects."""

from collections.abc import Sequence
from typing import Any, Literal

from pydantic import NonNegativeInt

from openclaw_gym._records import Record
from openclaw_gym.manifest import Manifest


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


def response_charge(
    plan: Manifest, turn: Turn
) -> int | Literal["invalid_response", "budget_exhausted"]:
    usage = turn.usage
    output = turn.request["max_output_tokens"]
    inputs = plan.limits.input_tokens_per_request
    if (usage.input or 0) > inputs or (usage.output or 0) > output:
        return "budget_exhausted"
    response = turn.response or {}
    model = plan.model.resolved
    if (
        response.get("status") != "completed"
        or not isinstance(response.get("output"), list)
        or (model is not None and response.get("model") != model)
    ):
        return "invalid_response"
    return inputs + output if usage.total is None else usage.total


def observed_totals(
    observations: Sequence[Usage],
) -> tuple[dict[str, int], dict[str, int | None]]:
    """Expose a token count only if every decision reported that dimension."""
    coverage = {}
    totals: dict[str, int | None] = {}
    for key in ("input", "cached", "output"):
        values = [getattr(item, key) for item in observations]
        known = [value for value in values if value is not None]
        coverage[key] = len(known)
        totals[key] = sum(known) if known and len(known) == len(observations) else None
    return coverage, totals


def accounting(plan: Manifest, turns: Sequence[Turn]) -> dict[str, Any]:
    """Report observed counts, pricing coverage and ceilings independently."""
    prices = plan.usd_per_million
    observations = [turn.usage for turn in turns]
    coverage, totals = observed_totals(observations)

    # An unanswered or invalid decision never releases its reservation.
    held = []
    accepted_tokens = 0
    for turn, usage in zip(turns, observations, strict=True):
        if usage.total is None or isinstance(response_charge(plan, turn), str):
            held.append(turn)
        else:
            accepted_tokens += usage.total

    def reservation(requests: Sequence[Turn]) -> tuple[int, float | None]:
        inputs = len(requests) * plan.limits.input_tokens_per_request
        outputs = sum(turn.request["max_output_tokens"] for turn in requests)
        cost = None
        if prices is not None:
            cost = (
                inputs * max(prices.input, prices.cached_input)
                + outputs * prices.output
            ) / 1_000_000
        return inputs + outputs, cost

    reserved_tokens, reserved_usd = reservation(turns)
    held_tokens, held_usd = reservation(held)
    estimate = None
    if prices is not None:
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
        "reserved_tokens": reserved_tokens,
        "charged_tokens": accepted_tokens + held_tokens,
        "held_requests": len(held),
        "held_tokens": held_tokens,
        "held_reservation_usd": held_usd,
        "observed_estimate_usd": estimate,
        "reservation_usd": reserved_usd,
        "invoice_usd": None,
    }

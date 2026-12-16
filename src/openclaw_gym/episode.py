"""One trainer step per model decision. The driver still owns the task and tools."""

import asyncio
from collections.abc import Awaitable, Callable
from copy import deepcopy
from time import monotonic_ns
from typing import Any, Literal, NamedTuple, Never, Self

from pydantic import model_validator

from openclaw_gym.accounting import Turn
from openclaw_gym.manifest import Manifest, Record, TrialSpec

Payload = dict[str, Any]
Decide = Callable[[Payload], Awaitable[Payload]]
Status = Literal[
    "graded",
    "setup_failed",
    "agent_failed",
    "verifier_failed",
    "timeout",
    "cancelled",
    "budget_exhausted",
    "invalid_response",
    "invalid_request",
]


class Outcome(Record):
    status: Status
    rewards: dict[str, float] | None = None
    reward_valid: bool = False
    error_type: str | None = None

    @model_validator(mode="after")
    def require_grade(self) -> Self:
        if self.status == "graded" and not (self.reward_valid and self.rewards):
            raise ValueError("graded episodes need a valid grader result")
        return self


class Frame(NamedTuple):
    observation: Payload | None
    reward: float | None
    terminated: bool
    truncated: bool
    info: Outcome | None


Driver = Callable[[Decide], Awaitable[Outcome]]


class StopEpisode(RuntimeError):
    """Stop a driver at the provider boundary, even if it handles agent errors."""


class Episode:
    """Single-consumer async environment. Each reset starts a fresh driver invocation."""

    def __init__(self, plan: Manifest, trial: TrialSpec, driver: Driver):
        if trial not in plan.trials:
            raise ValueError("trial is not in the manifest")
        self.plan, self.trial, self.driver = plan, trial, driver
        self._task: asyncio.Task[Frame] | None = None
        self._answer: asyncio.Future[Payload] | None = None
        self._offered = False
        self._waiting = False
        self.turns: list[Turn] = []
        self.outcome: Outcome | None = None
        self.elapsed_ms = 0

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.close()

    async def reset(self) -> Frame:
        if self._waiting:
            raise RuntimeError("another reset or step is in progress")
        await self.close()
        self._ready: asyncio.Future[Payload] = (
            asyncio.get_running_loop().create_future()
        )
        self._offered = False
        self._answer = None
        self.turns = []
        self.outcome = None
        self._halt: Status | None = None
        self._charged = 0
        self._start = monotonic_ns()
        self._task = asyncio.create_task(self._run())
        return await self._next()

    async def step(self, action: Payload) -> Frame:
        if self._waiting:
            raise RuntimeError("another reset or step is in progress")
        if not self._offered or self._answer is None:
            raise RuntimeError("step requires a pending observation")
        self._offered = False
        self._ready = asyncio.get_running_loop().create_future()
        # A deadline can expire while the policy is sampling. Join cleanup
        # and return the truncation without recording an undelivered reply.
        if not self._answer.done():
            self._answer.set_result(deepcopy(action))
        return await self._next()

    async def close(self) -> None:
        self._offered = False
        task = self._task
        if task is not None:
            if not task.done() and not task.cancelling():
                task.cancel()
            await asyncio.shield(task)

    async def _next(self) -> Frame:
        assert self._task is not None
        self._waiting = True
        try:
            await asyncio.wait(
                (self._ready, self._task), return_when=asyncio.FIRST_COMPLETED
            )
            if self._task.done():
                return self._task.result()
            self._offered = True
            return Frame(self._ready.result(), 0.0, False, False, None)
        except asyncio.CancelledError:
            await self.close()
            raise
        finally:
            self._waiting = False

    def _ms(self) -> int:
        return (monotonic_ns() - self._start) // 1_000_000

    def _stop(self, status: Status) -> Never:
        self._halt = self._halt or status
        raise StopEpisode(self._halt)

    async def _decide(self, request: Payload) -> Payload:
        limits = self.plan.limits
        model = self.plan.model
        if self._halt or (self._answer is not None and not self._answer.done()):
            self._stop("invalid_request")
        output = request.get("max_output_tokens", limits.output_tokens_per_request)
        if (
            request.get("model") != model.requested
            or type(output) is not int
            or output <= 0
        ):
            self._stop("invalid_request")
        output = min(output, limits.output_tokens_per_request)
        reserved = limits.input_tokens_per_request + output
        if (
            len(self.turns) >= limits.requests
            or self._charged + reserved > limits.total_tokens
        ):
            self._stop("budget_exhausted")
        request = {**request, "max_output_tokens": output}
        if model.service_tier is not None:
            request["service_tier"] = model.service_tier
        turn = Turn(request=deepcopy(request), requested_ms=self._ms())
        self.turns.append(turn)
        self._answer = asyncio.get_running_loop().create_future()
        self._ready.set_result(deepcopy(request))
        response = await self._answer
        if not isinstance(response, dict):
            self._stop("invalid_response")
        turn = turn.model_copy(update={"response": response, "answered_ms": self._ms()})
        self.turns[-1] = turn
        usage = turn.usage
        if (usage.input or 0) > limits.input_tokens_per_request or (
            usage.output or 0
        ) > output:
            self._stop("budget_exhausted")
        self._charged += reserved if usage.total is None else usage.total
        if (
            response.get("status") != "completed"
            or not isinstance(response.get("output"), list)
            or (model.resolved is not None and response.get("model") != model.resolved)
        ):
            self._stop("invalid_response")
        return deepcopy(response)

    async def _run(self) -> Frame:
        try:
            async with asyncio.timeout(self.plan.limits.episode_sec):
                result = await self.driver(self._decide)
        except asyncio.CancelledError:
            result = Outcome(status="cancelled")
        except TimeoutError:
            result = Outcome(status="timeout")
        except (RuntimeError, ValueError, OSError) as exc:
            result = Outcome(
                status="agent_failed" if self.turns else "setup_failed",
                error_type=type(exc).__name__,
            )
        if self._halt:
            result = result.model_copy(update={"status": self._halt})
        key = self.trial.task.reward_key
        if result.status == "graded" and key not in (result.rewards or {}):
            result = result.model_copy(update={"status": "verifier_failed"})
        self.elapsed_ms = self._ms()
        self.outcome = result
        graded = result.status == "graded"
        reward = (result.rewards or {}).get(key) if graded else None
        return Frame(None, reward, graded, not graded, result)

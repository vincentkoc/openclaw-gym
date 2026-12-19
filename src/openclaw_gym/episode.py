"""One trainer step per model decision. The driver still owns the task and tools."""

import asyncio
from collections.abc import Awaitable, Callable
from copy import deepcopy
from time import monotonic_ns
from typing import Any, Literal, NamedTuple, Never, Self

from pydantic import Field, model_validator

from openclaw_gym._records import Record
from openclaw_gym.accounting import Turn, response_charge
from openclaw_gym.manifest import Manifest, TrialSpec

Payload = dict[str, Any]
Decide = Callable[[Payload], Awaitable[Payload]]
Policy = Callable[[Payload], Payload | Awaitable[Payload]]
Send = Callable[[bytes, bool], Awaitable[None]]
Stream = Callable[[Payload, Send], Awaitable[tuple[Payload, bytes]]]
Status = Literal[
    "graded",
    "setup_failed",
    "agent_failed",
    "policy_failed",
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
    gateway_http_status: int | None = Field(
        default=None, ge=100, le=999, exclude_if=lambda value: value is None
    )

    @model_validator(mode="after")
    def require_grade(self) -> Self:
        if self.status == "graded" and not (self.reward_valid and self.rewards):
            raise ValueError("graded episodes need a valid grader result")
        return self

    def frame(self, key: str) -> "Frame":
        graded = self.status == "graded"
        reward = (self.rewards or {})[key] if graded else None
        return Frame(None, reward, graded, not graded, self.model_copy(deep=True))


class Frame(NamedTuple):
    observation: Payload | None
    reward: float | None
    terminated: bool
    truncated: bool
    info: Outcome | None

    @property
    def done(self) -> bool:
        return self.terminated or self.truncated


Driver = Callable[[Decide], Awaitable[Outcome]]


class StopEpisode(RuntimeError):
    """Stop a driver at the provider boundary, even if it handles agent errors."""


def prepare_request(
    plan: Manifest, request: Payload, count: int, charged: int
) -> Payload | Status:
    limits, model = plan.limits, plan.model
    reasoning = request.get("reasoning")
    if reasoning is not None and not isinstance(reasoning, dict):
        return "invalid_request"
    effort = (reasoning or {}).get("effort")
    if effort in (None, "none"):
        effort = "off"
    output = request.get("max_output_tokens", limits.output_tokens_per_request)
    if (
        (plan.incremental and request.get("stream") is not True)
        or request.get("model") != model.requested
        or effort != model.thinking
        or type(output) is not int
        or output <= 0
    ):
        return "invalid_request"
    output = min(output, limits.output_tokens_per_request)
    reserved = limits.input_tokens_per_request + output
    if count >= limits.requests or charged + reserved > limits.total_tokens:
        return "budget_exhausted"
    request = {**request, "max_output_tokens": output}
    if model.service_tier is not None:
        request["service_tier"] = model.service_tier
    return request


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
        self._receipt_ids: set[str] | None = None
        self.turns: list[Turn] = []
        self.outcome: Outcome | None = None
        self.elapsed_ms = 0

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.close()

    async def reset(self) -> Frame:
        await self._start_episode(None)
        return await self._next()

    @property
    def uses_gateway(self) -> bool:
        return self._receipt_ids is not None

    async def _start_episode(self, policy: Policy | None) -> asyncio.Task[Frame]:
        from openclaw_gym.gateway import ResponsesPolicy
        from openclaw_gym.harbor import HarborDriver

        gateway = policy if isinstance(policy, ResponsesPolicy) else None
        if self.plan.model.action_format and (
            gateway is None or not gateway.tokenless_loopback
        ):
            raise ValueError(
                "ollama-json-v1 requires a token-free loopback Responses policy"
            )
        if self.plan.incremental and gateway is None:
            raise ValueError(
                "incremental evaluation requires a Responses gateway rollout"
            )
        if self._waiting:
            raise RuntimeError("another reset or step is in progress")
        await self.close()
        # Keep the prior turns and outcome available for trace capture on refusal.
        if isinstance(self.driver, HarborDriver):
            self.driver.require_cleanup()
        self._ready: asyncio.Future[Payload] = (
            asyncio.get_running_loop().create_future()
        )
        self._offered = False
        self._answer = None
        self.turns = []
        self.outcome = None
        self._halt: Status | None = None
        self._policy_error: str | None = None
        self._gateway_status: int | None = None
        self._charged = 0
        self._receipt_ids = set() if gateway is not None else None
        stream = (
            gateway.stream if gateway is not None and self.plan.incremental else None
        )
        self._start = monotonic_ns()
        self._task = asyncio.create_task(self._run(stream))
        return self._task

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

    async def rollout(self, policy: Policy) -> Frame:
        """Drive one episode. Use async policies for I/O so deadlines can cancel them."""

        async def sample_action(request: Payload) -> Payload:
            if self.plan.model.action_format:
                from openclaw_gym._ollama import decide
                from openclaw_gym.gateway import ResponsesPolicy

                assert isinstance(policy, ResponsesPolicy) and self.plan.workspace_tools
                return await decide(policy, request, self.plan.workspace_tools)
            action = policy(request)
            return await action if isinstance(action, Awaitable) else action

        async with self:
            task = await self._start_episode(policy)
            if self.plan.incremental:
                return await asyncio.shield(task)
            frame = await self._next()
            while frame.observation is not None:
                assert self._answer is not None and self._task is not None
                sample = asyncio.create_task(sample_action(frame.observation))
                try:
                    await asyncio.wait(
                        (self._answer, sample), return_when=asyncio.FIRST_COMPLETED
                    )
                    if self._answer.done():
                        sample.cancel()
                        return await asyncio.shield(self._task)
                    error = sample.exception()
                    if error is not None:
                        self._halt = self._policy_failure(error)
                        await self.close()
                        return self._task.result()
                    action = sample.result()
                finally:
                    if not sample.done():
                        sample.cancel()
                    await asyncio.gather(sample, return_exceptions=True)
                frame = await self.step(action)
            return frame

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

    def _policy_failure(self, error: BaseException) -> Status:
        from openclaw_gym.gateway import http_status

        self._policy_error = type(error).__name__
        if self.uses_gateway:
            self._gateway_status = http_status(error)
        return "timeout" if isinstance(error, TimeoutError) else "policy_failed"

    def _stop(self, status: Status) -> Never:
        self._halt = self._halt or status
        raise StopEpisode(self._halt)

    def _reserve(self, request: Payload) -> Turn:
        if self._halt or (self.turns and self.turns[-1].response is None):
            self._stop("invalid_request")
        ready = prepare_request(self.plan, request, len(self.turns), self._charged)
        if isinstance(ready, str):
            self._stop(ready)
        turn = Turn(request=deepcopy(ready), requested_ms=self._ms())
        self.turns.append(turn)
        return turn

    def _claim_receipt(self, response: Payload) -> None:
        # A gateway ID can answer only one turn. Local trainers need no receipt.
        if self._receipt_ids is not None:
            if response["id"] in self._receipt_ids:
                self._stop("invalid_response")
            self._receipt_ids.add(response["id"])

    async def _decide(self, request: Payload) -> Payload:
        turn = self._reserve(request)
        self._answer = asyncio.get_running_loop().create_future()
        self._ready.set_result(deepcopy(turn.request))
        response = await self._answer
        if not isinstance(response, dict):
            self._stop("invalid_response")
        self._claim_receipt(response)
        turn = turn.model_copy(update={"response": response, "answered_ms": self._ms()})
        self.turns[-1] = turn
        charge = response_charge(self.plan, turn)
        if isinstance(charge, str):
            self._stop(charge)
        self._charged += charge
        return deepcopy(response)

    async def _run(self, stream: Stream | None) -> Frame:
        decide = StreamingDecision(self, stream) if stream else self._decide
        try:
            async with asyncio.timeout(self.plan.limits.episode_sec):
                result = await self.driver(decide)
        except asyncio.CancelledError:
            result = Outcome(status="cancelled")
        except TimeoutError:
            result = Outcome(status="timeout")
        except (RuntimeError, ValueError, OSError) as exc:
            result = Outcome(
                status="agent_failed" if self.turns else "setup_failed",
                error_type=type(exc).__name__,
            )
        if result.status == "graded" and (
            not self.turns or self.turns[-1].response is None
        ):
            self._halt = self._halt or "policy_failed"
        if self._halt:
            result = result.model_copy(
                update={
                    "status": self._halt,
                    "error_type": self._policy_error or result.error_type,
                    "gateway_http_status": self._gateway_status,
                }
            )
        key = self.trial.task.reward_key
        if result.status == "graded" and key not in (result.rewards or {}):
            result = result.model_copy(update={"status": "verifier_failed"})
        self.elapsed_ms = self._ms()
        self.outcome = result
        return result.frame(key)


class StreamingDecision:
    """Evaluation-only callback. Never release a reservation on a partial write."""

    def __init__(self, episode: Episode, stream: Stream):
        self.episode = episode
        self.stream = stream

    async def __call__(self, request: Payload, *, send: Send | None = None) -> Payload:
        env = self.episode
        if send is None:
            env._stop("invalid_request")
        turn = env._reserve(request)
        try:
            response, terminal = await self.stream(turn.request, send)
            env._claim_receipt(response)
            answered = turn.model_copy(update={"response": response})
            charge = response_charge(env.plan, answered)
            if isinstance(charge, str):
                env._stop(charge)
            await send(terminal, True)
        except StopEpisode:
            raise
        except (ValueError, RuntimeError, OSError) as exc:
            env._stop(env._policy_failure(exc))
        env.turns[-1] = answered.model_copy(update={"answered_ms": env._ms()})
        env._charged += charge
        return response

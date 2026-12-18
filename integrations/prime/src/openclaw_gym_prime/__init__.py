"""Prime Intellect Verifiers v1 plugin for an isolated OpenClaw Gym worker."""

from collections.abc import Iterator
from math import isfinite
from typing import Any

import httpx
import verifiers.v1 as vf
from openenv import GenericEnvClient
from pydantic import Field, FiniteFloat
from verifiers.v1.dialects import ResponsesDialect

from openclaw_gym_prime.chat import chat_request, responses_action

__all__ = ["OpenClawHarness", "OpenClawTaskset"]


class GymConfig(vf.TasksetConfig):
    manifest: str | None = Field(default=None, pattern=r"^sha256:[a-f0-9]{64}$")
    port: int = Field(default=8000, ge=1, le=65535)
    timeout_s: FiniteFloat = Field(default=1500, gt=0)


class GymData(vf.TaskData):
    manifest: str
    port: int
    timeout_s: float


class GymTask(vf.Task[GymData]):
    @vf.reward
    async def harbor(self, trace: vf.Trace) -> float:
        grade = trace.info.get("harbor_grade")
        if not isinstance(grade, float):
            raise vf.TaskError("missing Harbor grade")
        return grade


class OpenClawTaskset(vf.Taskset[GymTask, GymConfig]):
    def load(self) -> Iterator[GymTask]:
        config = self.config
        # vf-run first instantiates defaults by plugin ID to discover CLI fields.
        if config.manifest is None:
            raise ValueError("set env.taskset.manifest to the training plan digest")
        yield GymTask(
            GymData(
                id=config.manifest,
                name="openclaw",
                # Verifiers needs an opening prompt. OpenClaw supplies the actual
                # model input from the task on the pinned worker.
                prompt=f"Run OpenClaw training plan {config.manifest}",
                manifest=config.manifest,
                port=config.port,
                timeout_s=config.timeout_s,
            ),
            config.task,
        )


def policy_request(ctx: vf.ModelContext, request: dict[str, Any]) -> dict[str, Any]:
    body: dict[str, Any] = {**request, "stream": False, "store": False}
    effective = ResponsesDialect().apply_overrides(body, ctx.model, ctx.sampling)
    for key in (
        "model",
        "input",
        "tools",
        "max_output_tokens",
        "service_tier",
        "stream",
        "store",
    ):
        if body.get(key) != effective.get(key):
            raise vf.HarnessError(f"Verifiers changes pinned field {key}")
    if (body.get("reasoning") or {}).get("effort") != (
        effective.get("reasoning") or {}
    ).get("effort"):
        raise vf.HarnessError("reasoning effort does not match the OpenClaw plan")
    return body


def check_response(
    trace: vf.Trace, previous: int, response: dict[str, Any], *, require_tier: bool
) -> None:
    if len(trace.calls) != previous + 1 or trace.calls[-1].error is not None:
        raise vf.HarnessError("expected one successful intercepted call")
    usage = trace.calls[-1].usage
    raw = response.get("usage")
    if (
        response.get("status") != "completed"
        or not isinstance(response.get("output"), list)
        or any(
            not isinstance(response.get(k), str) or not response[k].strip()
            for k in ("id", "model")
        )
        or (require_tier and not response.get("service_tier"))
        or usage is None
        or not isinstance(raw, dict)
    ):
        raise vf.HarnessError("missing model completion, identity or usage")
    # A provider can return counts that parse but disagree with its own total.
    # Leave the worker decision unanswered so the full reservation stays held.
    counts = {
        "input_tokens": usage.input_tokens,
        "output_tokens": usage.completion_tokens,
    }
    if "total_tokens" in raw:
        counts["total_tokens"] = usage.total_tokens
    if (
        usage.prompt_tokens < 0
        or (usage.cached_input_tokens or 0) < 0
        or any(
            type(raw.get(k)) is not int or raw[k] != value or value < 0
            for k, value in counts.items()
        )
    ):
        raise vf.HarnessError("inconsistent model usage")
    for total, subset in (
        ("input_tokens", "cached_tokens"),
        ("output_tokens", "reasoning_tokens"),
    ):
        details = raw.get(f"{total}_details")
        if details is None:
            continue
        if not isinstance(details, dict):
            raise vf.HarnessError("invalid model usage details")
        if subset in details:
            value = details[subset]
            if type(value) is not int or not 0 <= value <= counts[total]:
                raise vf.HarnessError("inconsistent model usage details")


class OpenClawHarness(vf.Harness[vf.HarnessConfig]):
    # Only a loopback client runs here. All model-directed work runs inside Harbor.
    EXECUTES_CODE = False
    NEEDS_CONTAINER = False

    async def cleanup(self, trace: vf.Trace, runtime: vf.Runtime) -> None:
        # Verifiers tracks failed rollouts and exclusion from training separately.
        if "harbor_grade" not in trace.info:
            trace.drop("missing Harbor grade")

    async def launch(
        self,
        ctx: vf.ModelContext,
        trace: vf.Trace,
        runtime: vf.Runtime,
        endpoint: str,
        secret: str,
        mcp_urls: dict[str, str],
        data: vf.TaskData,
    ) -> vf.ProgramResult:
        if not isinstance(data, GymData):
            raise vf.HarnessError("expected the OpenClaw Gym taskset")
        if not isinstance(runtime.config, vf.SubprocessConfig):
            raise vf.HarnessError(
                "use the local subprocess runtime for the OpenEnv client"
            )
        train = isinstance(ctx.client, vf.TrainClientConfig)
        chat = train or self.config.dialect == "chat_completions"
        if self.config.dialect not in (
            "auto",
            "chat_completions" if chat else "responses",
        ):
            raise vf.HarnessError(
                "use Chat for the renderer or Responses for native policies"
            )
        path = "chat/completions" if chat else "responses"
        prepare = chat_request if chat else policy_request

        # Verifiers replaces the harness cap with its own sampling settings.
        if ctx.sampling.max_tokens is None or ctx.sampling.max_tokens <= 0:
            raise vf.HarnessError("set sampling.max_tokens to the plan output cap")
        async with (
            GenericEnvClient(
                base_url=f"http://127.0.0.1:{data.port}",
                message_timeout_s=data.timeout_s,
            ) as env,
            httpx.AsyncClient(
                timeout=data.timeout_s,
                trust_env=False,
                headers={"Authorization": f"Bearer {secret}"},
            ) as policy,
        ):
            frame = await env.reset(manifest=data.manifest, episode_id=trace.id)
            identity = frame.metadata or {}
            if identity.get("manifest") != data.manifest or not identity.get("attempt"):
                raise vf.HarnessError("unexpected OpenEnv training manifest or attempt")
            trace.info["gym_attempt"] = identity["attempt"]
            response_ids: set[str] = set()
            while True:
                if frame.metadata != identity:
                    raise vf.HarnessError("OpenEnv attempt changed during rollout")
                obs = frame.observation
                if frame.done:
                    outcome = obs.get("outcome") or {}
                    if (
                        obs.get("terminated") is not True
                        or obs.get("truncated") is not False
                        or outcome.get("status") != "graded"
                        or outcome.get("reward_valid") is not True
                        or type(frame.reward) not in (int, float)
                        or not isfinite(frame.reward)
                    ):
                        raise vf.HarnessError(
                            "OpenClaw episode ended without a valid grade"
                        )
                    trace.info["harbor_grade"] = float(frame.reward)
                    return vf.ProgramResult(exit_code=0, stdout="", stderr="")

                # The worker streams a completed action back to OpenClaw. Take
                # one JSON response from the Verifiers interceptor per step.
                previous = len(trace.calls)
                reply = await policy.post(
                    f"{endpoint}/{path}",
                    json=prepare(ctx, obs["request"]),
                )
                reply.raise_for_status()
                response = responses_action(reply.json()) if chat else reply.json()
                check_response(
                    trace,
                    previous,
                    response,
                    require_tier=obs["request"].get("service_tier") is not None,
                )
                if response["id"] in response_ids:
                    raise vf.HarnessError("duplicate model response ID")
                response_ids.add(response["id"])
                frame = await env.step({"response": response})

"""Hugging Face OpenEnv entry point for a single fruit-count worker."""

import argparse
from _thread import LockType
from functools import partial
from threading import Lock
from typing import Any, Self

import uvicorn
from fastapi import FastAPI
from fastapi.responses import RedirectResponse
from openenv.core.env_server import (
    Action,
    Environment,
    Observation,
    State,
    create_fastapi_app,
)
from pydantic import Field, model_validator

from openclaw_gym.episode import Episode
from openclaw_gym.manifest import Manifest
from openclaw_gym.openenv import (
    OpenClawAction,
    OpenClawEnvironment,
    OpenClawObservation,
)
from openclaw_gym.policy import PracticeTool, practice_action

from .driver import INSTRUCTION, drive


class PracticeAction(Action):
    operation: PracticeTool
    count: int | None = Field(default=None, strict=True, ge=0, le=999999)

    @model_validator(mode="after")
    def require_count(self) -> Self:
        if (self.operation == "write") != (self.count is not None):
            raise ValueError("only write takes a count and it is required")
        return self


class PracticeObservation(Observation):
    instruction: str = INSTRUCTION
    next_operation: PracticeTool | None
    result: str | None = None
    status: str
    truncated: bool


class PracticeEnvironment(Environment[PracticeAction, PracticeObservation, State]):
    REQUIRES_SINGLE_THREAD_EXECUTOR = True

    def __init__(self, episode: Episode, slot: LockType):
        super().__init__()
        self.worker = OpenClawEnvironment(episode, slot=slot)
        self.pending: PracticeTool | None = None

    @property
    def state(self) -> State:
        return self.worker.state

    def _observe(self, frame: OpenClawObservation) -> PracticeObservation:
        self.pending = None
        result = None
        if frame.request is not None:
            last = frame.request["input"][-1]
            if self.state.step_count == 0:
                self.pending = "read"
            elif last.get("type") == "function_call_output" and last.get("call_id") in (
                "call_read",
                "call_write",
            ):
                if last["call_id"] == "call_read":
                    self.pending = "write"
                    result = last["output"]
                else:
                    # The write receipt varies by session. The grader reads the file.
                    self.pending = "finish"
            else:
                self.close()
                raise RuntimeError("expected a practice tool result")
        return PracticeObservation(
            next_operation=self.pending,
            result=result,
            done=frame.done,
            reward=frame.reward,
            status=frame.outcome["status"] if frame.outcome else "running",
            truncated=frame.truncated,
        )

    def reset(
        self, seed: int | None = None, episode_id: str | None = None, **kwargs: Any
    ) -> PracticeObservation:
        return self._observe(self.worker.reset(seed=seed, episode_id=episode_id))

    def step(
        self, action: PracticeAction, timeout_s: float | None = None, **kwargs: Any
    ) -> PracticeObservation:
        if self.pending is None or action.operation != self.pending:
            raise ValueError("reset or use the observation's next_operation")
        reply = practice_action(action.operation, action.count)
        return self._observe(
            self.worker.step(OpenClawAction(response=reply), timeout_s=timeout_s)
        )

    def close(self) -> None:
        self.pending = None
        self.worker.close()


def create_app() -> FastAPI:
    plan = Manifest.practice()
    plan.check_inputs()
    episode = Episode(plan, plan.trial(), partial(drive, plan))
    api = create_fastapi_app(
        partial(PracticeEnvironment, episode, Lock()),
        PracticeAction,
        PracticeObservation,
        env_name="openclaw_practice",
        max_concurrent_envs=1,
        mode="simulation",
    )

    @api.get("/", include_in_schema=False)
    def index() -> RedirectResponse:
        return RedirectResponse("/docs")

    return api


app = create_app()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--host", default="127.0.0.1")
    args = parser.parse_args()
    uvicorn.run(app, host=args.host, port=args.port, access_log=False)


if __name__ == "__main__":
    main()

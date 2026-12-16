"""OpenEnv WebSocket worker for one pinned training trial."""

import argparse
from _thread import LockType
from functools import partial
from pathlib import Path
from threading import Lock
from typing import Any
from uuid import uuid4

import uvicorn
from fastapi import FastAPI, HTTPException
from openenv.core.env_server import (
    Action,
    Environment,
    Observation,
    State,
    create_fastapi_app,
)

from openclaw_gym.episode import Episode, Frame, Payload
from openclaw_gym.harbor import HarborDriver
from openclaw_gym.manifest import Manifest
from openclaw_gym.training import TrainingSession, check_training_episode


class OpenClawAction(Action):
    response: Payload


class OpenClawObservation(Observation):
    request: Payload | None
    terminated: bool
    truncated: bool
    outcome: Payload | None


class OpenClawEnvironment(Environment[OpenClawAction, OpenClawObservation, State]):
    """A stateful OpenEnv session. Only the trusted worker chooses the task."""

    REQUIRES_SINGLE_THREAD_EXECUTOR = True

    def __init__(self, episode: Episode, *, slot: LockType | None = None):
        super().__init__()
        self._session = TrainingSession(episode, save_trace=True)
        self._state = State()
        self._slot = slot or Lock()

    @property
    def state(self) -> State:
        return self._state

    def _observation(self, frame: Frame) -> OpenClawObservation:
        episode = self._session.episode
        metadata = {"manifest": episode.plan.digest, "trial": episode.trial.id}
        if isinstance(episode.driver, HarborDriver):
            metadata["attempt"] = episode.driver.private.name
        return OpenClawObservation(
            request=frame.observation,
            terminated=frame.terminated,
            truncated=frame.truncated,
            done=frame.terminated or frame.truncated,
            reward=frame.reward,
            outcome=frame.info.model_dump() if frame.info else None,
            metadata=metadata,
        )

    def reset(
        self,
        seed: int | None = None,
        episode_id: str | None = None,
        *,
        manifest: str | None = None,
        **kwargs: Any,
    ) -> OpenClawObservation:
        if manifest is not None and manifest != self._session.episode.plan.digest:
            raise ValueError("training manifest mismatch")
        self.close()
        # OpenEnv's stateless HTTP handlers and WebSocket factory are separate.
        # They must never drive the same Harbor attempt at the same time.
        if not self._slot.acquire(blocking=False):
            raise HTTPException(409, "training worker already in use")
        try:
            self._state = State(episode_id=episode_id or uuid4().hex)
            return self._observation(self._session.reset())
        finally:
            if not self._session.active:
                self._slot.release()

    def step(
        self, action: OpenClawAction, timeout_s: float | None = None, **kwargs: Any
    ) -> OpenClawObservation:
        if not self._session.active:
            raise RuntimeError("reset before stepping")
        try:
            frame = self._session.step(action.response, timeout_s=timeout_s)
            self._state.step_count += 1
            return self._observation(frame)
        finally:
            if not self._session.active:
                self._slot.release()

    def close(self) -> None:
        if self._session.active:
            try:
                self._session.close()
            finally:
                self._slot.release()


def create_app(episode: Episode) -> FastAPI:
    """Serve exactly one training episode at a time, including cleanup."""
    check_training_episode(episode)
    return create_fastapi_app(
        partial(OpenClawEnvironment, episode, slot=Lock()),
        OpenClawAction,
        OpenClawObservation,
        max_concurrent_envs=1,
        env_name="openclaw",
        mode="simulation",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tasks-dir", type=Path)
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    plan = Manifest.model_validate_json(args.manifest.read_bytes())
    if plan.split != "train" or len(plan.trials) != 1:
        parser.error("supply a training plan with one trial")
    plan.check_inputs(args.tasks_dir)
    plan.openclaw.verify(args.package)
    spec = plan.trials[0]
    driver = HarborDriver(plan, spec, args.package, args.output, args.tasks_dir)
    app = create_app(Episode(plan, spec, driver))
    args.output.mkdir(mode=0o700, parents=True)
    uvicorn.run(app, host="127.0.0.1", port=args.port, access_log=False)


if __name__ == "__main__":
    main()

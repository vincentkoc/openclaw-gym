"""Run a single training episode for synchronous consumers."""

import asyncio
from collections.abc import Callable, Coroutine
from contextlib import ExitStack
from typing import Any

from anyio.from_thread import BlockingPortal, start_blocking_portal

from openclaw_gym.episode import Episode, Frame, Payload
from openclaw_gym.harbor import HarborDriver
from openclaw_gym.trace import Trace


def check_training_episode(episode: Episode) -> None:
    if episode.plan.split != "train":
        raise ValueError("expected a training plan")
    driver = episode.driver
    if isinstance(driver, HarborDriver) and (driver.plan, driver.spec) != (
        episode.plan,
        episode.trial,
    ):
        raise ValueError("expected the matching Harbor driver")


class TrainingSession:
    """Keep the driver, its deadlines and cancellation on one live event loop."""

    def __init__(self, episode: Episode, *, save_trace: bool = False):
        check_training_episode(episode)
        self.episode = episode
        self._save_trace = save_trace
        self._stack = ExitStack()
        self._portal: BlockingPortal | None = None

    def _check_cleanup(self) -> None:
        driver = self.episode.driver
        if isinstance(driver, HarborDriver) and any(
            record.project_removed is not True for record in driver.runtimes
        ):
            raise RuntimeError("Harbor cleanup unconfirmed, reconcile before reset")

    def close(self) -> None:
        if self._portal is not None:
            self._portal = None
            self._stack.close()
            if self._save_trace and isinstance(self.episode.driver, HarborDriver):
                Trace.capture(self.episode).save(
                    self.episode.driver.private / "trace.json"
                )
            self._check_cleanup()

    def reset(self) -> Frame:
        self.close()
        self._check_cleanup()
        self._portal = self._stack.enter_context(start_blocking_portal())
        self._stack.callback(self._portal.call, self.episode.close)
        return self._advance(self.episode.reset)

    @property
    def active(self) -> bool:
        return self._portal is not None

    def step(self, action: Payload, *, timeout_s: float | None = None) -> Frame:
        async def submit() -> Frame:
            async with asyncio.timeout(timeout_s):
                return await self.episode.step(action)

        return self._advance(submit)

    def _advance(self, call: Callable[[], Coroutine[Any, Any, Frame]]) -> Frame:
        if self._portal is None:
            raise RuntimeError("reset before stepping")
        try:
            frame = self._portal.call(call)
        except BaseException:
            self.close()
            raise
        if frame.observation is None:
            self.close()
        return frame

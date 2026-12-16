"""Gymnasium's synchronous API over native OpenClaw policy decisions."""

from typing import Any

import gymnasium as gym

from openclaw_gym.episode import Episode, Payload
from openclaw_gym.training import TrainingSession


class ResponsesSpace(gym.Space[Payload]):
    """Variable-length Responses dictionaries, including tool definitions and calls."""

    def __init__(self, episode: Episode, *, action: bool):
        super().__init__()
        self.model = episode.plan.model
        self.action = action

    @property
    def is_np_flattenable(self) -> bool:
        return False

    def contains(self, x: Any) -> bool:
        if not isinstance(x, dict):
            return False
        if not self.action:
            return not x or x.get("model") == self.model.requested
        return (
            x.get("status") == "completed"
            and isinstance(x.get("output"), list)
            and (self.model.resolved is None or x.get("model") == self.model.resolved)
        )

    def sample(self, mask: Any = None, probability: Any = None) -> Payload:
        if mask is not None or probability is not None:
            raise gym.error.Error(
                "Responses sampling does not support masks or weights"
            )
        if not self.action:
            return {"model": self.model.requested, "input": []}
        suffix = int(self.np_random.integers(2**32))
        return {
            "id": f"resp_{suffix}",
            "object": "response",
            "model": self.model.resolved or self.model.requested,
            "status": "completed",
            "output": [
                {
                    "id": f"msg_{suffix}",
                    "role": "assistant",
                    "type": "message",
                    "status": "completed",
                    "content": [
                        {"type": "output_text", "text": "Done.", "annotations": []}
                    ],
                }
            ],
        }


class OpenClawEnv(gym.Env[Payload, Payload]):
    def __init__(self, episode: Episode):
        self.episode = episode
        self._session = TrainingSession(episode)
        self.observation_space = ResponsesSpace(episode, action=False)
        self.action_space = ResponsesSpace(episode, action=True)

    def reset(
        self, *, seed: int | None = None, options: Payload | None = None
    ) -> tuple[Payload, Payload]:
        super().reset(seed=seed)
        frame = self._session.reset()
        if frame.observation is None:
            assert frame.info is not None
            raise gym.error.Error(
                f"episode ended before first decision ({frame.info.status})"
            )
        return frame.observation, {
            "trial": self.episode.trial.id,
            "manifest": self.episode.plan.digest,
        }

    def step(self, action: Payload) -> tuple[Payload, float, bool, bool, Payload]:
        if not self._session.active:
            raise gym.error.ResetNeeded("reset before stepping")
        frame = self._session.step(action)
        info: Payload = {"reward_known": frame.reward is not None}
        if frame.info is not None:
            info["outcome"] = frame.info.model_dump()
        # Gymnasium requires a scalar reward even on a failed attempt.
        return (
            frame.observation or {},
            frame.reward if frame.reward is not None else 0.0,
            frame.terminated,
            frame.truncated,
            info,
        )

    def close(self) -> None:
        self._session.close()


gym.register(
    id="OpenClaw-v0",
    entry_point="openclaw_gym.gymnasium:OpenClawEnv",
    nondeterministic=True,
)

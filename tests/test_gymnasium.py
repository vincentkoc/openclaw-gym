import asyncio
import threading
from pathlib import Path

import gymnasium as gym
import pytest
from gymnasium.utils.env_checker import check_env

from openclaw_gym.episode import Episode, Outcome
from openclaw_gym.gymnasium import OpenClawEnv
from openclaw_gym.harbor import HarborDriver
from openclaw_gym.manifest import Manifest
from openclaw_gym.runtime import Runtime

PLAN = Manifest.model_validate_json(Path("examples/practice.json").read_bytes())
REQUEST = {
    "model": PLAN.model.requested,
    "input": [{"type": "additional_tools", "tools": [{"name": "read"}]}],
}
GRADE = Outcome(status="graded", rewards={"reward": 0, "aux": 1}, reward_valid=True)


async def driver(decide):
    await decide(REQUEST)
    await decide(dict(REQUEST, input=["large" * 100_000]))
    return GRADE


def episode(run=driver):
    return Episode(PLAN, PLAN.trials[0], run)


def test_gymnasium_checker_and_registered_environment():
    with OpenClawEnv(episode()) as env:
        check_env(env, skip_render_check=True)
        assert env.observation_space.sample() in env.observation_space
        assert {} not in env.action_space
        assert not env.action_space.is_np_flattenable
    with gym.make("openclaw_gym.gymnasium:OpenClaw-v0", episode=episode()) as wrapped:
        observation, info = wrapped.reset(seed=123)
        assert observation["input"] == REQUEST["input"]
        assert observation in wrapped.observation_space
        assert info["trial"] == PLAN.trials[0].id
        action = wrapped.action_space.sample()
        assert action in wrapped.action_space
        observation, reward, terminated, truncated, info = wrapped.step(action)
        assert len(observation["input"][0]) == 500_000
        assert reward == 0 and not terminated and not truncated
        observation, reward, terminated, truncated, info = wrapped.step(action)
        assert observation == {} and observation in wrapped.observation_space
        assert reward == 0 and terminated and not truncated and info["reward_known"]
        assert info["outcome"] == GRADE.model_dump()
        with pytest.raises(gym.error.ResetNeeded):
            wrapped.step(action)


def test_reset_failure_and_truncation_never_become_grades():
    async def fail(decide):
        raise OSError("private")

    with OpenClawEnv(episode(fail)) as env:
        with pytest.raises(gym.error.Error, match="setup_failed") as exc:
            env.reset()
        assert "private" not in str(exc.value)
        assert env.episode.outcome is not None
        assert env.episode.outcome.status == "setup_failed"

    with OpenClawEnv(episode()) as env:
        env.reset()
        observation, reward, terminated, truncated, info = env.step({})
        assert observation == {} and reward == 0 and truncated and not terminated
        assert (
            not info["reward_known"] and info["outcome"]["status"] == "invalid_response"
        )


def test_deadline_runs_while_the_synchronous_policy_is_idle():
    ended = threading.Event()

    async def timeout(decide):
        try:
            async with asyncio.timeout(0.25):
                await decide(REQUEST)
        finally:
            ended.set()

    with OpenClawEnv(episode(timeout)) as env:
        env.reset()
        assert ended.wait(3)
        *_, terminated, truncated, info = env.step(env.action_space.sample())
        assert truncated and not terminated and info["outcome"]["status"] == "timeout"
        assert env.episode.turns[0].response is None


def test_repeated_reset_and_close_join_the_driver():
    active = []

    async def run(decide):
        assert not active
        active.append(True)
        try:
            await decide(REQUEST)
        finally:
            await asyncio.sleep(0)
            active.pop()
        return GRADE

    env = OpenClawEnv(episode(run))
    env.reset()
    env.reset()
    assert active == [True]
    env.close()
    env.close()
    assert not active


def test_reject_evaluation_and_unconfirmed_teardown(tmp_path):
    plan = PLAN.model_copy(update={"split": "evaluation"})
    with pytest.raises(ValueError, match="training"):
        OpenClawEnv(Episode(plan, plan.trials[0], driver))

    class Unclean(HarborDriver):
        async def __call__(self, decide):
            self.runtimes.append(Runtime("only-this-project", self.spec.task.resources))
            await decide(REQUEST)
            return GRADE

    instance = Unclean(PLAN, PLAN.trials[0], tmp_path, tmp_path)
    env = OpenClawEnv(episode(instance))
    env.reset()
    with pytest.raises(RuntimeError, match="cleanup"):
        env.step(env.action_space.sample())
    with pytest.raises(RuntimeError, match="cleanup"):
        env.reset()
    env.close()
    assert len(instance.runtimes) == 1

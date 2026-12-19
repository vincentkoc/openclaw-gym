import asyncio
import json

import pytest
from harbor.models.trial.result import ExceptionInfo, TimingInfo
from harbor.models.verifier.result import VerifierResult
from harbor.trial.trial import Trial

from openclaw_gym.agent import PolicyAgent
from openclaw_gym.episode import Episode, Outcome
from openclaw_gym.harbor import HarborDriver, outcome, task_config
from openclaw_gym.manifest import Manifest
from openclaw_gym.runtime import ObservedDocker

PLAN = Manifest.practice()
SPEC = PLAN.trials[0]


def test_workspace_tools_are_enforced_by_the_native_registry(tmp_path):
    assert "workspace_tools" not in PLAN.model_dump()
    plan = PLAN.with_workspace_tools("write", "read")
    assert plan.digest != PLAN.digest
    assert plan.digest == PLAN.with_workspace_tools("read", "write").digest
    assert Manifest.model_validate_json(plan.model_dump_json()) == plan
    trial = asyncio.run(
        Trial.create(HarborDriver(plan, SPEC, tmp_path / "unused", tmp_path).config())
    )
    try:
        assert isinstance(trial.agent, PolicyAgent)
        tools = trial.agent._build_full_openclaw_config()["tools"]
        assert tools["allow"] == ["read", "write"]
        assert tools["toolSearch"] is False
        assert {"skills_read", "apply_patch", "message", "ask_user"} <= set(
            tools["deny"]
        )
        assert not set(tools["allow"]).intersection(tools["deny"])
    finally:
        trial._close_logger_handler()


@pytest.mark.parametrize(
    "tools", [[], ["read", "read"], ["group:fs"], ["*"], ["browser"]]
)
def test_workspace_tools_are_explicit_and_nonempty(tools):
    with pytest.raises(ValueError):
        Manifest.model_validate_json(
            json.dumps({**PLAN.model_dump(mode="json"), "workspace_tools": tools})
        )


def test_harbor_resolves_the_installed_agent_and_retains_raw_grades(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("OPENAI_API_KEY", "host-test-value")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://example.invalid/v1")
    driver = HarborDriver(PLAN, SPEC, tmp_path / "unused", tmp_path)
    config = driver.config()
    trial = asyncio.run(Trial.create(config))
    try:
        assert trial.environment_build_timeout_sec == 600
        assert trial.agent_timeout_sec == 120
        assert trial.agent_setup_timeout_sec == 600
        assert trial.verifier_timeout_sec == 30
        assert isinstance(trial.agent, PolicyAgent)
        assert trial.agent.extra_env == {}
        assert trial.agent._build_full_openclaw_config()["tools"]["deny"] == [
            "message",
            "ask_user",
        ]
        assert isinstance(trial.agent_environment, ObservedDocker)
        assert config.environment.delete
        assert "host-test-value" not in config.model_dump_json()
        assert config.trial_name != driver.config().trial_name
        SPEC.task.verify(trial.task)

        trial._init_result()
        result = trial.result
        result.agent_execution = TimingInfo()
        result.verifier = TimingInfo()
        result.verifier_result = VerifierResult(rewards={"reward": 0, "detail": 0.25})
        assert outcome(result, False) == Outcome(
            status="graded", rewards={"reward": 0, "detail": 0.25}, reward_valid=True
        )
        result.exception_info = ExceptionInfo.from_exception(RuntimeError())
        failure = outcome(result, True)
        assert (
            failure.status == "agent_failed"
            and failure.rewards == result.verifier_result.rewards
        )
        assert outcome(result, False).status == "verifier_failed"
        result.exception_info = ExceptionInfo.from_exception(TimeoutError())
        assert outcome(result, True).status == "timeout"
    finally:
        trial._close_logger_handler()


def test_package_failure_and_reset_do_not_allocate_docker(tmp_path):
    package = tmp_path / "missing"
    driver = HarborDriver(PLAN, SPEC, package, tmp_path / "runs")

    async def fail_twice():
        async with Episode(PLAN, SPEC, driver) as env:
            assert (await env.reset()).info == Outcome(
                status="setup_failed", error_type="FileNotFoundError"
            )
            first = driver.private
            assert first.stat().st_mode & 0o777 == 0o700
            package.write_bytes(b"wrong package")
            frame = await env.reset()
            assert frame.info == Outcome(status="setup_failed", error_type="ValueError")
            assert frame.reward is None and frame.truncated
            assert not driver.runtimes and not driver.result and driver.private != first

    asyncio.run(fail_twice())


def test_registry_task_uses_exact_package_ref():
    data = json.loads(PLAN.model_dump_json())
    data["split"] = "evaluation"
    data["trials"][0]["task"].update(name="benchmark/example", source="registry")
    task = Manifest.model_validate_json(json.dumps(data)).trials[0].task
    config = task_config(task, None)
    assert (
        config.name == task.name and config.ref == task.digest and config.path is None
    )

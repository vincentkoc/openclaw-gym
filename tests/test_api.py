"""The public Python surface also works outside a source checkout."""

import asyncio
import json
import subprocess
import sys
from pathlib import Path

import pytest

import openclaw_gym as gym

from . import EXAMPLE


def test_demo_uses_bundled_input_and_resets_the_simulated_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    env = gym.demo()
    assert env.plan == gym.Manifest.practice()
    task = env.trial.task.path(None)

    async def play():
        async with env:
            request = (await env.reset()).observation
            assert request is not None
            assert (
                request["input"][0]["content"] == (task / "instruction.md").read_text()
            )
            frame = await env.step(gym.practice(request))
            assert frame.observation is not None
            fruit = frame.observation["input"][-1]["output"]
            assert fruit == (task / "environment/fruit.txt").read_text()
            assert fruit.splitlines().count("pear") == 3
            assert (await env.step(gym.practice_action("write", 2))).reward == 0
            wrong = await env.step(gym.practice_action("finish"))
            assert wrong.terminated and wrong.reward == 0

            right = await env.rollout(gym.practice)
            assert right.terminated and right.reward == 1
            assert len(env.turns) == 3
            with pytest.raises(ValueError, match="Harbor driver"):
                gym.Trace.capture(env)
            await env.reset()
            empty = await env.step(gym.practice_action("finish"))
            assert empty.terminated and empty.reward == 0

    asyncio.run(play())
    assert not list(tmp_path.iterdir())


def test_demo_never_follows_a_policy_path(tmp_path):
    destination = tmp_path / "unexpected.txt"
    action = gym.practice_action("write", 3)
    action["output"][0]["arguments"] = json.dumps(
        {"path": str(destination), "content": "3\n"}
    )
    end = asyncio.run(gym.demo().rollout(lambda _: action))
    assert end.truncated and end.reward is None
    assert end.info is not None and end.info.status == "invalid_response"
    assert not destination.exists()


def test_installed_practice_plan_roundtrips_without_overwrite(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    plan = gym.Manifest.practice()
    assert plan == gym.Manifest.load(EXAMPLE)
    plan.check_inputs()
    assert plan.trial() == plan.trial("practice-1")
    plan.save("plan.json")
    assert gym.Manifest.load("plan.json").digest == plan.digest
    assert Path("plan.json").stat().st_mode & 0o777 == 0o600
    with pytest.raises(FileExistsError):
        plan.save("plan.json")


def test_installed_cli_creates_an_offline_plan(tmp_path):
    command = ["openclaw-gym", "init", "--output", "local.json"]
    created = subprocess.run(
        command, check=False, cwd=tmp_path, capture_output=True, text=True
    )
    assert created.returncode == 0, created.stderr
    plan = tmp_path / "local.json"
    original = plan.read_bytes()
    checked = subprocess.run(
        ["openclaw-gym", "validate", plan], check=True, capture_output=True, text=True
    )
    assert json.loads(checked.stdout)["manifest"] == gym.Manifest.load(EXAMPLE).digest
    assert (
        subprocess.run(
            command, check=False, cwd=tmp_path, capture_output=True
        ).returncode
        == 2
    )
    assert plan.read_bytes() == original


def test_trial_selection_is_explicit_and_rejects_unknown_ids():
    plan = gym.Manifest.practice()
    first = gym.TrialSpec(id="first", task=plan.trial().task)
    plan = plan.with_trials(first, plan.trial())
    assert plan.trial("practice-1") == plan.trials[1]
    with pytest.raises(ValueError, match="trial_id"):
        plan.trial()
    with pytest.raises(ValueError, match="trial ID"):
        plan.trial("absent")


def test_base_import_does_not_load_optional_integrations_or_harbor_driver(tmp_path):
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from openclaw_gym import Episode, Frame, Manifest, Outcome, ResponsesPolicy, Trace, practice

Manifest.practice()
for name in ("gymnasium", "openenv", "datasets", "openclaw_gym.harbor"):
    assert name not in sys.modules, name
""",
        ],
        cwd=tmp_path,
        check=True,
    )


def test_make_binds_the_same_trial_to_harbor_without_launching(tmp_path):
    from openclaw_gym.harbor import HarborDriver

    practice = gym.Manifest.practice()
    second = gym.TrialSpec(id="second", task=practice.trial().task)
    plan = practice.with_trials(practice.trial(), second)
    root = tmp_path / "runs"
    env = gym.make(plan, package="openclaw.tgz", output=root, trial_id="second")
    assert isinstance(env, gym.Episode)
    assert isinstance(env.driver, HarborDriver)
    assert env.driver.plan is env.plan is plan
    assert env.driver.spec is env.trial is plan.trial("second")
    assert env.driver.output == root
    assert env.driver.config().task is not env.driver.config().task
    assert not root.exists()


def test_run_is_serial_private_and_returns_lazy_traces(tmp_path, monkeypatch):
    from openclaw_gym.harbor import HarborDriver

    plan = gym.Manifest.practice()
    second = gym.TrialSpec(id="second", task=plan.trial().task)
    plan = plan.with_trials(plan.trial(), second)
    events = []

    async def trial(self, decide):
        self.private = self.output / self.spec.id
        events.append(self.spec.id)
        await decide({"model": plan.model.requested, "input": ["private"]})
        return gym.Outcome(status="graded", reward_valid=True, rewards={"reward": 0.0})

    def policy_for(name):
        async def policy(request):
            events.append(name)
            return {"model": plan.model.resolved, "status": "completed", "output": []}

        return policy

    monkeypatch.setattr(HarborDriver, "__call__", trial)
    root = tmp_path / "run"
    policies = {"second": policy_for("B"), "practice-1": policy_for("A")}
    result = asyncio.run(gym.run(plan, package="unused", output=root, policy=policies))
    assert events == ["practice-1", "A", "second", "B"]
    assert result.ok
    assert result.trace_paths == (root / "0001.json", root / "0002.json")
    assert root.stat().st_mode & 0o777 == 0o700
    assert all(path.stat().st_mode & 0o777 == 0o600 for path in result.trace_paths)
    assert [trace.summary()["reward"] for trace in result.traces()] == [0.0, 0.0]
    with pytest.raises(FileExistsError):
        asyncio.run(gym.run(plan, package="unused", output=root, policy=policies))
    assert len(events) == 4


def test_ambiguous_policies_are_rejected_before_the_first_attempt(tmp_path):
    data = json.loads(EXAMPLE.read_text())
    data["model"].update(provider="trainer", resolved=None)
    data["trials"].append(dict(data["trials"][0], id="second"))
    plan = gym.Manifest.model_validate_json(json.dumps(data))
    output = tmp_path / "run"
    endpoint = gym.ResponsesPolicy("http://127.0.0.1/responses")
    for policy in (
        None,
        endpoint,
        {"practice-1": endpoint},
        {"practice-1": endpoint, "unexpected": endpoint},
    ):
        with pytest.raises(ValueError, match="policy|policies"):
            asyncio.run(gym.run(plan, package="unused", output=output, policy=policy))
        assert not output.exists()


def test_make_requires_task_root_before_binding_a_local_trial(tmp_path):
    plan = gym.Manifest.practice()
    task = gym.TaskRef.from_local(plan.trial().task.path(None))
    plan = plan.with_trials(gym.TrialSpec(id="local", task=task))
    with pytest.raises(ValueError, match="tasks.dir"):
        gym.make(plan, package="unused", output=tmp_path / "unused")


def test_builtin_and_immediate_policies_use_the_same_rollout(tmp_path, monkeypatch):
    from openclaw_gym.harbor import HarborDriver

    plan = gym.Manifest.practice()

    async def trial(self, decide):
        self.private = self.output / self.spec.id
        action = await decide(
            {"model": plan.model.requested, "input": [{"type": "message"}]}
        )
        assert action["output"][0]["name"] == "read"
        return gym.Outcome(status="graded", rewards={"reward": 1}, reward_valid=True)

    monkeypatch.setattr(HarborDriver, "__call__", trial)
    for i, policy in enumerate(
        (None, gym.practice, lambda request: gym.practice(request))
    ):
        result = asyncio.run(
            gym.run(plan, package="unused", output=tmp_path / str(i), policy=policy)
        )
        assert result.ok
        (trace,) = result.traces()
        assert trace.outcome.status == "graded"


def test_run_cancellation_joins_cleanup_and_keeps_unanswered_trace(
    tmp_path, monkeypatch
):
    from openclaw_gym.harbor import HarborDriver

    plan = gym.Manifest.practice()
    output = tmp_path / "cancelled"
    events = []

    async def trial(self, decide):
        self.private = self.output / self.spec.id
        try:
            await decide({"model": plan.model.requested})
        finally:
            await asyncio.sleep(0)
            events.append("driver closed")

    async def exercise():
        sampling = asyncio.Event()

        async def policy(request):
            sampling.set()
            try:
                await asyncio.Event().wait()
            finally:
                events.append("sample cancelled")

        task = asyncio.create_task(
            gym.run(plan, package="unused", output=output, policy=policy)
        )
        async with asyncio.timeout(5):
            await sampling.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

    monkeypatch.setattr(HarborDriver, "__call__", trial)
    asyncio.run(exercise())
    assert events == ["sample cancelled", "driver closed"]
    trace = gym.Trace.load(output / "0001.json")
    assert trace.outcome.status == "cancelled"
    assert trace.summary()["accounting"]["held_requests"] == 1
    assert not list(trace.transitions())


def test_python_and_module_cli_validate_the_same_pins_offline(tmp_path):
    plan = gym.Manifest.practice()
    local = tmp_path / "plan.json"
    plan.save(local)
    checked = subprocess.run(
        [sys.executable, "-m", "openclaw_gym", "validate", local],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
    )
    report = asyncio.run(gym.validate(plan))
    assert report == json.loads(checked.stdout)
    assert report["package_checked"] is False
    assert report["pending_registry_tasks"] == []
    invalid = tmp_path / "bad.tgz"
    invalid.write_bytes(b"wrong package")
    with pytest.raises(ValueError, match="digest"):
        asyncio.run(gym.validate(plan, package=invalid))


def test_training_builder_preserves_pins_without_inheriting_a_profile():
    sample = gym.Manifest.practice()
    plan = gym.Manifest.training(
        trials=sample.trials,
        openclaw=sample.openclaw,
        limits=sample.limits,
        model=sample.model,
    )
    assert plan.digest == sample.digest
    trainer = gym.Model(
        provider="local",
        requested="my-model",
        resolved=None,
        thinking="medium",
        service_tier=None,
    )
    local = gym.Manifest.training(
        trials=sample.trials,
        openclaw=sample.openclaw,
        limits=sample.limits,
        model=trainer,
        node_version="24.22.3",
        artifact_transfer="safe-directory-modes-v1",
    )
    assert local.model == trainer and local.digest != sample.digest
    assert local.split == "train" and local.evaluation is None
    assert local.usd_per_million is None
    local.check_inputs()


def test_training_builder_rejects_an_evaluation_registry_task():
    from .evaluation.fixtures import evaluation, parse

    held_out = parse(evaluation())
    with pytest.raises(ValueError, match="evaluation only"):
        gym.Manifest.training(
            trials=held_out.trials,
            openclaw=held_out.openclaw,
            limits=held_out.limits,
            model=held_out.model,
        )

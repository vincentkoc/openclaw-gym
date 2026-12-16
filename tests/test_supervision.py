"""Scope runtime evidence and post-teardown queries to one Harbor project."""

import argparse
import asyncio
import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from harbor.environments.docker.docker import DockerEnvironment
from harbor.trial.hooks import TrialEvent
from harbor.trial.single_step import SingleStepTrial
from harbor.trial.trial import Trial

from openclaw_gym.cli import _practice, _run
from openclaw_gym.episode import Episode, Outcome
from openclaw_gym.harbor import HarborDriver
from openclaw_gym.manifest import Manifest, Package
from openclaw_gym.runtime import ObservedDocker, Runtime, observe
from openclaw_gym.trace import Trace

PLAN = Manifest.model_validate_json(Path("examples/practice.json").read_bytes())
CONTAINER = "1" * 64
IMAGE = "sha256:" + "2" * 64


def stub_engine(monkeypatch, mode):
    commands = []

    async def start(self, force_build):
        assert not force_build

    async def stop(self, delete):
        assert delete
        commands.append("harbor-stop")

    async def compose(self, command, *, timeout_sec):
        assert command == ["ps", "-q", "main"]
        return SimpleNamespace(stdout=CONTAINER + "\n", return_code=0)

    async def observe_runtime(self, *args):
        if args[:2] == ("container", "inspect"):
            assert args[-1] == CONTAINER
            running = "false" if mode == "exited" else "true"
            project = "other" if mode == "wrong_project" else self.session_id
            return f"{CONTAINER} {IMAGE} {running} {project} main"
        assert args[-2:] == (
            "--filter",
            "label=com.docker.compose.project=" + self.session_id,
        )
        assert commands and commands[0] == "harbor-stop"
        commands.append(args[0])
        if mode == "unknown":
            raise RuntimeError("inspection failed")
        return "retained" if args[0] == mode else ""

    monkeypatch.setattr(DockerEnvironment, "start", start)
    monkeypatch.setattr(DockerEnvironment, "stop", stop)
    monkeypatch.setattr(ObservedDocker, "_run_docker_compose_command", compose)
    monkeypatch.setattr(ObservedDocker, "_observe", observe_runtime)
    return commands


@pytest.mark.parametrize(
    "mode",
    ["clean", "wrong_project", "exited", "network", "volume", "container", "unknown"],
)
def test_harbor_shutdown_checks_only_its_own_project(tmp_path, monkeypatch, mode):
    commands = stub_engine(monkeypatch, mode)

    async def exercise():
        driver = HarborDriver(PLAN, PLAN.trials[0], tmp_path / "unused", tmp_path)
        trial = await Trial.create(driver.config())
        env = trial.agent_environment
        try:
            with observe(trial, PLAN, driver.runtimes):
                if mode in ("wrong_project", "exited"):
                    with pytest.raises(RuntimeError, match="running main"):
                        await env.start(False)
                else:
                    await env.start(False)
                (record,) = driver.runtimes
                if mode in ("wrong_project", "exited"):
                    assert record.image_id is record.container_id is None
                else:
                    assert (record.container_id, record.image_id) == (CONTAINER, IMAGE)
                if mode in ("network", "volume", "container", "unknown"):
                    with pytest.raises(RuntimeError):
                        await env.stop(True)
                else:
                    await env.stop(True)
                assert record.stopped.is_set()
                if mode == "unknown":
                    assert record.project_removed is None
                else:
                    assert commands == ["harbor-stop", "container", "network", "volume"]
                    assert record.containers_removed is (mode != "container")
                    assert record.project_removed is (
                        mode not in ("network", "volume", "container")
                    )
        finally:
            trial._close_logger_handler()

    asyncio.run(exercise())


def test_cancel_joins_harbor_shielded_stop_before_trace_capture(tmp_path, monkeypatch):
    commands = stub_engine(monkeypatch, "clean")
    stopping, release, finalized = asyncio.Event(), asyncio.Event(), asyncio.Event()
    stop = DockerEnvironment.stop

    async def delayed_stop(self, delete):
        stopping.set()
        await asyncio.wait_for(release.wait(), 5)
        await stop(self, delete)

    async def on_end(event):
        finalized.set()

    async def run(self):
        self.add_hook(TrialEvent.END, on_end)
        await self.agent.decide({"model": PLAN.model.requested})

    # Exercise Harbor's real Trial.run, lock check, shield and END hook, with
    # only the package, engine and in-task work replaced by local fixtures.
    monkeypatch.setattr(Package, "verify", lambda self, path: None)
    monkeypatch.setattr(Trial, "_prepare", Trial._setup_agent_environment)
    monkeypatch.setattr(SingleStepTrial, "_run", run)
    monkeypatch.setattr(DockerEnvironment, "stop", delayed_stop)

    async def exercise():
        spec = PLAN.trials[0]
        driver = HarborDriver(PLAN, spec, tmp_path / "unused", tmp_path)
        async with asyncio.timeout(5), Episode(PLAN, spec, driver) as env:
            assert (await env.reset()).observation
            reply = {"status": "completed", "model": PLAN.model.resolved, "output": []}
            step = asyncio.create_task(env.step(reply))
            try:
                await stopping.wait()
                step.cancel()
                await finalized.wait()
                assert not step.done() and not commands
            finally:
                release.set()
            with pytest.raises(asyncio.CancelledError):
                await step
            trace = Trace.capture(env)
            assert trace.outcome.status == "cancelled"
            assert trace.environments[0].project_removed is True
            assert commands == ["harbor-stop", "container", "network", "volume"]

    asyncio.run(exercise())


def test_cancelling_buffered_compose_wait_reaps_owned_process_before_return():
    async def exercise():
        process = await asyncio.create_subprocess_exec(
            sys.executable,
            "-c",
            "import time; time.sleep(30)",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            waiter = asyncio.create_task(
                ObservedDocker._collect_buffered_output(
                    process, timeout_sec=None, stdin_data=None
                )
            )
            await asyncio.sleep(0)
            waiter.cancel()
            with pytest.raises(asyncio.CancelledError):
                await waiter
            assert process.returncode is not None
        finally:
            if process.returncode is None:
                await DockerEnvironment._terminate_process(process)

    asyncio.run(exercise())


@pytest.mark.parametrize("removed", [False, None])
def test_async_reset_keeps_uncertain_attempt_until_cleanup(tmp_path, removed):
    spec = PLAN.trials[0]
    driver = HarborDriver(PLAN, spec, tmp_path / "missing", tmp_path / "runs")

    async def exercise():
        async with Episode(PLAN, spec, driver) as env:
            first = await env.reset()
            assert first.info and first.info.status == "setup_failed"
            # A clean agent does not establish removal of a separate verifier.
            verifier = Runtime("verifier", spec.task.resources, project_removed=removed)
            driver.runtimes.extend(
                [Runtime("agent", spec.task.resources, project_removed=True), verifier]
            )
            previous = Trace.capture(env)
            with pytest.raises(RuntimeError, match="cleanup"):
                await env.reset()
            with pytest.raises(RuntimeError, match="cleanup"):
                await driver(_practice)
            assert Trace.capture(env) == previous
            assert [p.name for p in driver.output.iterdir()] == [previous.attempt]
            verifier.project_removed = True
            assert (await env.reset()).truncated
            assert driver.private.name != previous.attempt

    asyncio.run(exercise())


@pytest.mark.parametrize("removed", [False, None])
def test_cli_stops_before_next_trial_with_unconfirmed_project(
    tmp_path, monkeypatch, removed
):
    first = PLAN.trials[0]
    plan = PLAN.model_copy(
        update={"trials": (first, first.model_copy(update={"id": "next"}))}
    )
    started = []

    async def driver(self, decide):
        self.private = tmp_path / "attempt"
        started.append(self.spec.id)
        self.runtimes.append(
            Runtime(
                "owned",
                first.task.resources,
                containers_removed=True,
                project_removed=removed,
            )
        )
        await decide({"model": plan.model.requested})
        return Outcome(status="graded", reward_valid=True, rewards={"reward": 1.0})

    async def sample(request):
        return {"model": plan.model.resolved, "status": "completed", "output": []}

    monkeypatch.setattr(HarborDriver, "__call__", driver)
    report = io.StringIO()
    args = argparse.Namespace(
        output=tmp_path, package=tmp_path / "unused", tasks_dir=None, gateway=None
    )
    assert asyncio.run(_run(plan, args, report, [sample, sample])) == 1
    assert started == [first.id]
    summary = json.loads(report.getvalue())
    assert summary["reward"] == 1
    assert summary["environments"][0]["project_removed"] is removed

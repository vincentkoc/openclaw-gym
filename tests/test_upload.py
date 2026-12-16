"""Exercise the real gym config producer with an implicit non-root image user."""

import asyncio
import json
import os
import stat
from pathlib import Path

import pytest
from harbor.environments.base import ExecResult
from harbor.models.agent.context import AgentContext
from harbor.trial.trial import Trial

from openclaw_gym.agent import ROOT, PolicyAgent
from openclaw_gym.harbor import HarborDriver
from openclaw_gym.manifest import Manifest

PLAN = Manifest.model_validate_json(Path("examples/practice.json").read_bytes())


@pytest.mark.parametrize("mask", [0o022, 0o077])
def test_image_user_gets_a_private_job_even_without_a_task_user(
    tmp_path, monkeypatch, mask
):
    jobs = []
    transfers = []

    async def upload(source, target):
        if source.name == "transfer":
            jobs.append(
                (stat.S_IMODE(source.stat().st_mode), json.loads(source.read_bytes()))
            )

    async def run(command, **kwargs):
        stdout = ""
        if "id -u && id -g" in command:
            assert kwargs["user"] is None
            stdout = "65534\n2000\nreadonly\n"
        elif "chown" in command and "mv -T" in command:
            assert kwargs["user"] == "root"
            transfers.append(command)
        elif "command -v npm" in command:
            stdout = "24.22.3\n/usr/bin/npm\n"
        elif "npm --version" in command:
            stdout = "24.22.3\n11.0.0\n"
        elif f"node {ROOT}/bridge.mjs" in command:
            raise RuntimeError("stop before agent launch")
        return ExecResult(return_code=0, stdout=stdout)

    async def exercise():
        driver = HarborDriver(PLAN, PLAN.trials[0], tmp_path / "unused", tmp_path)
        trial = await Trial.create(driver.config())
        try:
            agent, env = trial.agent, trial.agent_environment
            assert isinstance(agent, PolicyAgent)
            assert env.default_user is None
            agent.plan = PLAN
            agent.package = driver.package
            monkeypatch.setattr(env, "upload_file", upload)
            monkeypatch.setattr(env, "exec", run)
            await agent.setup(env)
            context = AgentContext()
            with pytest.raises(RuntimeError, match="stop before agent launch"):
                await agent.run("private task", env, context)
            ((mode, job),) = jobs
            assert mode == 0o600
            assert job["config"]["agents"]["defaults"]["skipBootstrap"]
            assert len(transfers) == 3
            assert transfers[-1].endswith(f" {ROOT}/job.json")
            assert all(
                "chown 65534:2000 " in c and "chmod 600 " in c for c in transfers
            )
            assert context.metadata and (
                context.metadata["uid"],
                context.metadata["gid"],
            ) == (65534, 2000)
        finally:
            trial._close_logger_handler()

    before = os.umask(mask)
    try:
        asyncio.run(exercise())
    finally:
        os.umask(before)

"""Exercise Harbor 0.27's real installer commands with a recording environment."""

import asyncio
from pathlib import Path

import pytest
from harbor.environments.base import ExecResult
from harbor.trial.trial import Trial
from pydantic import ValidationError

from openclaw_gym.agent import PolicyAgent
from openclaw_gym.harbor import HarborDriver
from openclaw_gym.manifest import Manifest

PLAN = Manifest.model_validate_json(Path("examples/practice.json").read_bytes())
PIN = "24.22.3"


def test_optional_node_pin_changes_manifest_identity():
    assert "node_version" not in PLAN.model_dump()
    plan = Manifest.model_validate(dict(PLAN.model_dump(), node_version=PIN))
    assert plan.digest != PLAN.digest
    for bad in ("24", "latest", "26.0.0-beta", "24.1.1 && exit"):
        with pytest.raises(ValidationError):
            Manifest.model_validate(dict(PLAN.model_dump(), node_version=bad))


@pytest.mark.parametrize(
    "image_node, actual", [(PIN, PIN), ("24.24.0", PIN), (None, PIN), (None, "24.23.0")]
)
def test_real_harbor_install_selects_and_checks_requested_node(
    tmp_path, monkeypatch, image_node, actual
):
    commands = []

    async def run(command, **kwargs):
        commands.append(command)
        if "id -u" in command:
            stdout = "1000\n1000\nreadonly\n"
        elif "command -v npm" in command:
            if image_node is None:
                return ExecResult(stdout="", return_code=127)
            stdout = f"{image_node}\n/bin/npm\n"
        elif "process.versions.node" in command:
            stdout = f"{actual}\n11.6.0\n"
        else:
            stdout = ""
        return ExecResult(stdout=stdout, return_code=0)

    async def skip_deps(self, environment, dependencies):
        assert dependencies == ("curl", "ca_certificates")

    async def upload(source_path, target_path):
        assert target_path.startswith("/installed-agent/")

    async def exercise():
        plan = PLAN.model_copy(update={"node_version": PIN})
        driver = HarborDriver(plan, plan.trials[0], tmp_path / "source.tgz", tmp_path)
        trial = await Trial.create(driver.config())
        try:
            agent = trial.agent
            assert isinstance(agent, PolicyAgent)
            agent.plan = plan
            agent.package = driver.package
            env = trial.agent_environment
            monkeypatch.setattr(env, "exec", run)
            monkeypatch.setattr(env, "upload_file", upload)
            monkeypatch.setattr(PolicyAgent, "ensure_system_dependencies", skip_deps)
            if actual != PIN:
                with pytest.raises(RuntimeError, match="Node"):
                    await agent.setup(env)
                return
            await agent.setup(env)
            assert agent.node == PIN and agent.npm == "11.6.0"
            if image_node == PIN:
                assert not any("nvm install" in cmd for cmd in commands)
                assert any("npm install --prefix" in cmd for cmd in commands)
            else:
                assert any(cmd.endswith(f"nvm install {PIN}") for cmd in commands)
                assert any(
                    f"nvm use {PIN} && npm install -g openclaw@file:" in cmd
                    for cmd in commands
                )
                assert f"nvm use --silent {PIN}" in agent.node_prefix
            assert agent.version() == plan.openclaw.version
        finally:
            trial._close_logger_handler()

    asyncio.run(exercise())

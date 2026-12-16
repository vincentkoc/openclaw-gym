"""Check the native launch configuration and Node exports with synthetic CLIs."""

import asyncio
import json
import os
import subprocess
from unittest.mock import AsyncMock, MagicMock

import pytest
from harbor.agents.factory import AgentFactory
from harbor.environments.base import ExecResult
from harbor.models.agent.context import AgentContext

from openclaw_gym.agent import PolicyAgent
from openclaw_gym.episode import prepare_request
from openclaw_gym.harbor import HarborDriver
from openclaw_gym.manifest import Manifest
from openclaw_gym.policy import BRIDGE, as_stream, launch
from openclaw_gym.timing import family_events

from .fixtures import (
    MODE,
    TASK_NATIVE_MODE,
    evaluation,
    install_synthetic_clis,
    parse,
)


def staged_job(tmp_path, monkeypatch, writable, mode=MODE):
    raw = evaluation()
    raw["evaluation"]["mode"] = mode
    plan = parse(raw)
    driver = HarborDriver(
        plan,
        plan.trials[0],
        tmp_path / "agent",
        tmp_path,
        exporter_package=tmp_path / "exporter",
    )
    agent = AgentFactory.create_agent_from_config(
        driver.config().agent, logs_dir=tmp_path
    )
    assert isinstance(agent, PolicyAgent)
    assert agent.options.disable_web_search
    agent.plan, agent.package, agent.exporter_package = (
        plan,
        driver.package,
        driver.exporter_package,
    )
    env = MagicMock()
    env.upload_file = AsyncMock()
    commands, jobs = [], []

    async def execute(command, **kwargs):
        commands.append(command)
        stdout = ""
        if "id -u" in command:
            stdout = "1000\n1001\n" + ("writable" if writable else "readonly")
        elif "process.versions.node" in command:
            stdout = "24.22.3\n11.19.1\n"
        elif "bridge.mjs" in command and "node " in command:
            raise RuntimeError("job staged")
        return ExecResult(return_code=0, stdout=stdout)

    async def upload(path, destination):
        if path.name == "transfer":
            jobs.append(json.loads(path.read_bytes()))

    env.exec = execute
    env.upload_file.side_effect = upload
    monkeypatch.setattr(agent, "ensure_system_dependencies", AsyncMock())
    asyncio.run(agent.setup(env))
    with pytest.raises(RuntimeError, match="job staged"):
        asyncio.run(agent.run("private", env, AgentContext()))
    fallback = MagicMock()
    monkeypatch.setattr(agent, "_parse_stdout", fallback)
    agent.populate_context_post_run(AgentContext())
    fallback.assert_not_called()
    assert any("nvm install 24.22.3" in c for c in commands)
    assert any(
        "npm install --global file:/installed-agent/openclaw-atif.tgz" in c
        for c in commands
    )
    assert any(
        "3e08269865e21d8e77e897196893457b25217a0e40f2dba9e3c26a50eb4fe776" in c
        and "sha256sum -c" in c
        for c in commands
    )
    assert any(
        "chown 1000:1001" in c and "chmod 600" in c and c.endswith("openclaw-atif.tgz")
        for c in commands
    )
    return jobs[0]


@pytest.mark.parametrize("writable", [True, False])
@pytest.mark.parametrize("mode", [MODE, TASK_NATIVE_MODE])
def test_native_harbor_configuration_preserves_model_defaults_and_headless_denials(
    tmp_path, monkeypatch, writable, mode
):
    raw = evaluation()
    raw["evaluation"]["mode"] = mode
    plan = parse(raw)
    job = staged_job(tmp_path, monkeypatch, writable, mode)
    assert job["evaluation"]["mode"] == mode
    config = job["config"]
    assert config["tools"]["deny"] == ["message", "ask_user", "group:web"]
    defaults = config["agents"]["defaults"]
    assert defaults["workspace"] == "."
    assert "model" not in defaults
    assert defaults.get("skipBootstrap") is (None if writable else True)
    assert defaults["models"]["openai/test-model"] == {
        "agentRuntime": {"id": "openclaw"},
        "params": {"serviceTier": "priority"},
    }
    assert config["models"]["providers"]["openai"]["models"] == [
        {"id": "test-model", "name": "test-model"}
    ]
    request = {"model": "test-model", "reasoning": {"effort": "medium"}}
    assert prepare_request(plan, request, 0, 0) == {
        **request,
        "max_output_tokens": 16384,
        "service_tier": "priority",
    }


def run_node_bridge(tmp_path, job, status, **extra_env):
    # Let developers run the synthetic binaries on their installed Node.
    job["nodeVersion"] = subprocess.check_output(
        ["node", "-p", "process.versions.node"], text=True
    ).strip()
    package = install_synthetic_clis(tmp_path, job, status)
    for name, data in (
        ("job.json", json.dumps(job).encode()),
        ("reply-1.sse", as_stream({"status": "completed", "output": []})),
    ):
        path = tmp_path / name
        path.touch(mode=0o600)
        path.write_bytes(data)
    return subprocess.run(
        ["node", BRIDGE, tmp_path, package],
        cwd=tmp_path,
        env={
            "PATH": os.environ["PATH"],
            "HOME": str(tmp_path),
            "TEST_EXPORT_STATUS": status,
            **extra_env,
        },
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )


def test_default_bridge_does_not_add_openai_environment(tmp_path):
    plan = Manifest.practice()
    child = run_node_bridge(tmp_path, launch(plan, "fixture", {}), "default")
    assert child.returncode == 0, child.stderr
    assert not (tmp_path / "setup.txt").exists()
    assert (tmp_path / "openclaw.txt").read_text().strip() == "agent"
    assert (tmp_path / "export.txt").read_text().strip() == "sessions"


@pytest.mark.parametrize("status", ["complete", "partial", "wrong-build"])
def test_node_setup_and_pinned_family_export(tmp_path, monkeypatch, status):
    writable = status == "complete"
    job = staged_job(tmp_path, monkeypatch, writable)
    logs = tmp_path / "logs"
    job["logs"] = str(logs)
    env = {}
    if status == "complete":
        job["config"]["models"]["providers"]["openai"]["apiKey"] = "config-canary"
        env.update(
            OPENAI_API_KEY="host-provider-canary",
            OPENAI_API_KEYS="host-rotation-canary",
            OPENAI_BASE_URL="https://example.invalid/v1",
            OPENCLAW_GYM_TOKEN_1="first-trial-canary",
            OPENCLAW_GYM_TOKEN_12="later-trial-canary",
        )
    child = run_node_bridge(tmp_path, job, status, **env)
    if status == "wrong-build":
        assert child.returncode and "ATIF build mismatch" in child.stderr
        assert not (tmp_path / "setup.txt").exists()
        return
    assert child.returncode == 0, child.stderr
    assert child.stdout.strip() == "gym-request 1"
    setup = json.loads((tmp_path / "setup.txt").read_text())
    config = json.loads((tmp_path / "openclaw.json").read_text())
    assert setup["baseUrl"] == config["models"]["providers"]["openai"]["baseUrl"]
    assert ("--skip-bootstrap" in setup["args"]) != writable
    runtime = json.loads((tmp_path / "runtime.json").read_bytes())
    assert (
        runtime["family"]["session"] == (tmp_path / "openclaw.txt").read_text().strip()
    )
    assert runtime["agentOk"]
    actual, events = family_events(logs, {"runtime": runtime})
    assert actual == status
    if status == "partial":
        assert events is None
        return
    assert events and events.response_ids == ("resp_test",)
    (source,) = (logs / "atif-source").rglob("events.jsonl")
    for path in (source, logs / "atif/trajectory.json"):
        original = path.read_bytes()
        path.write_bytes(original + b" ")
        assert family_events(logs, {"runtime": runtime}) == ("unavailable", None)
        path.write_bytes(original)

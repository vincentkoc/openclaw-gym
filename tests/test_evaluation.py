"""Exercise the frozen evaluation policy with synthetic inputs and no worker."""

import asyncio
import json
import os
import shutil
import subprocess
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
from harbor.agents.factory import AgentFactory
from harbor.environments.base import ExecResult
from harbor.environments.docker.docker import DockerEnvironment
from harbor.environments.factory import EnvironmentFactory
from harbor.models.agent.context import AgentContext
from harbor.models.task.verifier_mode import resolve_verifier_environment_definition
from harbor.models.trial.config import ResourceMode
from harbor.publisher.packager import Packager
from harbor.trial.trial import Trial
from pydantic import ValidationError

from openclaw_gym.agent import PolicyAgent
from openclaw_gym.episode import Episode, Outcome, prepare_request
from openclaw_gym.harbor import HarborDriver
from openclaw_gym.manifest import PRACTICE, Manifest, Resources
from openclaw_gym.policy import BRIDGE, as_stream, launch
from openclaw_gym.runtime import ObservedDocker, observe
from openclaw_gym.timing import family_events
from openclaw_gym.trace import Trace

MODE = "terminal-bench-2026-12-16"
TASK_NATIVE_MODE = "terminal-bench-task-native-2026-12-16"


def evaluation():
    return {
        "schema_version": "openclaw-gym/v1",
        "split": "evaluation",
        "evaluation": {"mode": MODE},
        "harbor": "0.27.0",
        "openclaw": {
            "version": "2026.12.12",
            "commit": "a424da71de98ccc4e0fc38523c971a1160fbce9a",
            "digest": "sha256:6b219dc203757409aba79207d602c237685b747d59c1fc429d4402eb72f1ab50",
        },
        "node_version": "24.22.3",
        "artifact_transfer": "safe-directory-modes-v1",
        "model": {
            "provider": "openai",
            "requested": "test-model",
            "resolved": None,
            "thinking": "medium",
            "service_tier": "priority",
        },
        "limits": {
            "agent_sec": 900,
            "setup_sec": 1200,
            "episode_sec": 2700,
            "requests": 80,
            "input_tokens_per_request": 1050000,
            "output_tokens_per_request": 16384,
            "total_tokens": 4032768,
        },
        "usd_per_million": None,
        "trials": [
            {
                "id": "test",
                "task": {
                    "source": "registry",
                    "name": "example/synthetic",
                    "digest": "sha256:" + "0" * 64,
                    "resources": {
                        "cpus": 2,
                        "memory_mb": 4096,
                        "storage_mb": 10240,
                        "gpus": 0,
                    },
                    "reward_key": "reward",
                },
            }
        ],
    }


def parse(data):
    return Manifest.model_validate_json(json.dumps(data))


def test_incremental_transport_has_a_distinct_evaluation_identity():
    raw = evaluation()
    original = parse(raw)
    raw["evaluation"]["transport"] = "incremental-sse"
    stream = parse(raw)
    assert stream.digest != original.digest and stream.evaluation is not None
    assert stream.evaluation.baseline_comparable is False
    assert parse(stream.model_dump(mode="json")) == stream
    raw["split"] = "train"
    with pytest.raises(ValidationError, match="evaluation only"):
        parse(raw)


@pytest.mark.parametrize("mode", [MODE, TASK_NATIVE_MODE])
def test_explicit_frozen_mode_is_pinned_and_evaluation_only(mode):
    data = evaluation()
    data["evaluation"]["mode"] = mode
    plan = parse(data)
    ordinary = parse({k: v for k, v in data.items() if k != "evaluation"})
    assert plan.digest != ordinary.digest
    assert "evaluation" not in ordinary.model_dump()
    with pytest.raises(ValueError, match="requires Terminal-Bench mode"):
        ordinary.check_exporter(Path("extra.tgz"), required=False)
    assert parse(plan.model_dump(mode="json")) == plan
    for key, value in (
        ("split", "train"),
        ("node_version", "24.25.0"),
        ("artifact_transfer", None),
        ("model.thinking", "low"),
        ("model.provider", "fixture"),
        ("model.service_tier", "default"),
        ("openclaw.digest", "sha256:" + "0" * 64),
        ("evaluation.exporter.commit", "a" * 40),
        ("evaluation.exporter.digest", "sha256:" + "b" * 64),
        ("evaluation.baseline_comparable", True),
        ("evaluation.transport", "streaming"),
        ("limits.output_tokens_per_request", 32768),
    ):
        raw = plan.model_dump(mode="json")
        target = raw
        *parents, field = key.split(".")
        for parent in parents:
            target = target[parent]
        target[field] = value
        with pytest.raises(ValidationError):
            parse(raw)
    if mode == MODE:
        for field, value in (("cpus", 1), ("memory_mb", 8192)):
            raw = evaluation()
            raw["trials"][0]["task"]["resources"][field] = value
            with pytest.raises(ValidationError, match="frozen"):
                parse(raw)
    raw = plan.model_dump(mode="json")
    raw["trials"][0]["task"]["resources"]["gpus"] = 1
    with pytest.raises(ValidationError):
        parse(raw)


@pytest.mark.parametrize(
    ("mode", "transport"),
    [
        (None, None),
        (MODE, "buffered-responses-to-sse"),
        (MODE, "incremental-sse"),
        (TASK_NATIVE_MODE, "buffered-responses-to-sse"),
        (TASK_NATIVE_MODE, "incremental-sse"),
    ],
)
def test_harbor_resources_match_the_selected_profile(
    tmp_path, monkeypatch, mode, transport
):
    raw = evaluation()
    if mode:
        raw["evaluation"].update(mode=mode, transport=transport)
    else:
        del raw["evaluation"]
    ref = raw["trials"][0]["task"]
    task = shutil.copytree(PRACTICE, tmp_path / ref["name"])
    config = task / "task.toml"
    config.write_text(
        config.read_text()
        .replace("openclaw-gym/fruit-count", ref["name"])
        .replace("[verifier]", '[verifier]\nenvironment_mode = "separate"')
        + "\n[verifier.environment]\ncpus=1\nmemory_mb=2048\nstorage_mb=8192\ngpus=0\n"
    )
    native = mode == TASK_NATIVE_MODE
    if native:
        config.write_text(
            config.read_text()
            .replace("cpus = 2", "cpus = 1.5")
            .replace("memory_mb = 4096", "memory_mb = 3072")
        )
        ref["resources"].update(cpus=1.5, memory_mb=3072)
    digest, _ = Packager.compute_content_hash(task)
    ref.update(source="local", digest="sha256:" + digest)
    plan = parse(raw)
    driver = HarborDriver(plan, plan.trials[0], tmp_path / "unused", tmp_path, tmp_path)
    generated = driver.config()

    # Exercise both native factory paths and the resource file Harbor would
    # pass to Compose. Never start the environments or run a task.
    start = ObservedDocker.start
    monkeypatch.setattr(ObservedDocker, "start", AsyncMock())
    monkeypatch.setattr(ObservedDocker, "stop", AsyncMock())
    monkeypatch.setattr(
        DockerEnvironment, "start", AsyncMock(side_effect=AssertionError)
    )

    async def limits(env):
        assert isinstance(env, ObservedDocker)
        try:
            path = await env._write_resources_compose_file()
            return json.loads(path.read_bytes())["services"]["main"]
        finally:
            env._cleanup_resources_compose_file()

    async def exercise():
        trial = await Trial.create(generated)
        try:
            definition = resolve_verifier_environment_definition(
                trial.task.config, trial.task.paths, None
            )
            assert definition is not None
            network = trial._network_plan(env_config=definition.config)
            async with trial._separate_verifier_env(
                definition, key="trial", plan=network
            ) as verifier:
                agent = trial.agent_environment
                assert await limits(agent) == {
                    "cpus": 1.5 if native else 2,
                    "mem_limit": "3072m" if native else "4096m",
                }
                expected = (2, 4096) if mode == MODE else (1, 2048)
                assert await limits(verifier) == {
                    "cpus": expected[0],
                    "mem_limit": f"{expected[1]}m",
                }
                actual = Resources.declared(verifier.task_env_config)
                assert (actual.cpus, actual.memory_mb) == expected
                assert actual.storage_mb == 8192 and actual.gpus == 0
                if mode:
                    # A runtime mutation must not redefine either phase's contract.
                    for environment in (agent, verifier):
                        assert isinstance(environment, ObservedDocker)
                        original_cpus = environment.task_env_config.cpus
                        assert original_cpus is not None
                        environment.task_env_config.cpus = original_cpus + 1
                        with (
                            observe(trial, plan, driver.runtimes),
                            pytest.raises(RuntimeError, match="Terminal-Bench limits"),
                        ):
                            await start(environment, False)
                        assert not driver.runtimes
                        environment.task_env_config.cpus = original_cpus
            if mode:
                with monkeypatch.context() as patches:
                    patches.setattr(ObservedDocker, "start", start)
                    with (
                        observe(trial, plan, driver.runtimes),
                        pytest.raises(RuntimeError, match="Terminal-Bench"),
                    ):
                        async with trial._separate_verifier_env(
                            definition, key="unexpected", plan=network
                        ):
                            pytest.fail("unexpected verifier environment started")
                    assert not driver.runtimes
            declared = driver.spec.task.verify(trial.task)
            assert declared and (declared.cpus, declared.memory_mb) == (1, 2048)
        finally:
            trial._close_logger_handler()

    asyncio.run(exercise())
    env = generated.environment
    assert (env.override_cpus, env.override_memory_mb, env.override_gpus) == (
        (2, 4096, 0) if mode == MODE else (None, None, None)
    )
    enforcement = ResourceMode.LIMIT if mode else ResourceMode.AUTO
    assert env.cpu_enforcement_policy == env.memory_enforcement_policy == enforcement
    assert env.override_storage_mb is None
    assert Packager.compute_content_hash(task)[0] == digest


@pytest.mark.parametrize(
    ("transport", "digest"),
    [
        (
            "buffered-responses-to-sse",
            "sha256:63cdc7b13355f678009297680f75f8cc3141525077f5540b77746a9ec98ceaf0",
        ),
        (
            "incremental-sse",
            "sha256:1fede95211e830e155ab366e4a7a2391d82b06f0e06b768911cc954baef416a6",
        ),
    ],
)
def test_task_native_mode_does_not_rewrite_frozen_manifest_identity(transport, digest):
    raw = evaluation()
    raw["evaluation"]["transport"] = transport
    original = parse(raw)
    assert original.digest == digest
    raw["evaluation"]["mode"] = TASK_NATIVE_MODE
    native = parse(raw)
    expected = original.model_dump(mode="json")
    expected["evaluation"]["mode"] = TASK_NATIVE_MODE
    assert native.model_dump(mode="json") == expected
    assert native.digest != original.digest


def test_task_native_shared_verifier_keeps_the_agent_environment(tmp_path, monkeypatch):
    raw = evaluation()
    raw["evaluation"]["mode"] = TASK_NATIVE_MODE
    ref = raw["trials"][0]["task"]
    task = shutil.copytree(PRACTICE, tmp_path / ref["name"])
    config = task / "task.toml"
    config.write_text(
        config.read_text()
        .replace("openclaw-gym/fruit-count", ref["name"])
        .replace("cpus = 2", "cpus = 1.5")
        .replace("memory_mb = 4096", "memory_mb = 3072")
    )
    digest, _ = Packager.compute_content_hash(task)
    ref.update(source="local", digest="sha256:" + digest)
    ref["resources"].update(cpus=1.5, memory_mb=3072)
    plan = parse(raw)
    driver = HarborDriver(plan, plan.trials[0], tmp_path / "unused", tmp_path, tmp_path)
    monkeypatch.setattr(
        DockerEnvironment, "start", AsyncMock(side_effect=AssertionError)
    )

    async def exercise():
        trial = await Trial.create(driver.config())
        try:
            assert (
                resolve_verifier_environment_definition(
                    trial.task.config, trial.task.paths, None
                )
                is None
            )
            assert driver.spec.task.verify(trial.task) is None
            environment = trial.agent_environment
            assert isinstance(environment, ObservedDocker)
            try:
                path = await environment._write_resources_compose_file()
                assert json.loads(path.read_bytes())["services"]["main"] == {
                    "cpus": 1.5,
                    "mem_limit": "3072m",
                }
            finally:
                environment._cleanup_resources_compose_file()
            unexpected = EnvironmentFactory.create_environment_from_config(
                config=trial.config.environment,
                environment_dir=trial.task.paths.environment_dir,
                environment_name=trial.task.short_name,
                session_id=f"{trial.config.trial_name}__unexpected",
                trial_paths=trial.paths,
                task_env_config=trial.task.config.environment,
                stream=False,
            )
            assert isinstance(unexpected, ObservedDocker)
            with (
                observe(trial, plan, driver.runtimes),
                pytest.raises(RuntimeError, match="unexpected Terminal-Bench"),
            ):
                await unexpected.start(False)
            assert not driver.runtimes
        finally:
            trial._close_logger_handler()

    asyncio.run(exercise())
    assert Packager.compute_content_hash(task)[0] == digest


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


def test_cli_discloses_transport_and_requires_the_exporter_before_launch(tmp_path):
    file = tmp_path / "plan.json"
    file.write_text(json.dumps(evaluation()))
    result = subprocess.run(
        ["openclaw-gym", "validate", file], text=True, capture_output=True, check=True
    )
    status = json.loads(result.stdout)
    assert not status["exporter_checked"]
    assert status["evaluation"]["baseline_comparable"] is False
    assert status["evaluation"]["transport"] == "buffered-responses-to-sse"
    assert (
        status["evaluation"]["exporter"]["commit"]
        == "52f0726a3ae8a4e1ef35f622f7de7f1dbb6713bd"
    )
    output = tmp_path / "run"
    rejected = subprocess.run(
        [
            "openclaw-gym",
            "run",
            file,
            "--package",
            tmp_path / "unused",
            "--gateway",
            "https://example.invalid/v1/responses",
            "--output",
            output,
        ],
        check=False,
        text=True,
        capture_output=True,
    )
    assert rejected.returncode == 2 and "--exporter-package" in rejected.stderr
    assert not output.exists()


@pytest.mark.parametrize("served", ["fast", "priority"])
def test_missing_family_export_preserves_zero_grade_and_replay_only(tmp_path, served):
    plan = parse(evaluation())

    class Graded(HarborDriver):
        async def __call__(self, decide):
            self.private = tmp_path / "attempt"
            self.private.mkdir()
            # Even if the bundled exporter left events, they are not family evidence.
            (self.private / "events.jsonl").write_text("{}")
            await decide({"model": "test-model", "reasoning": {"effort": "medium"}})
            return Outcome(status="graded", rewards={"reward": 0}, reward_valid=True)

    driver = Graded(plan, plan.trials[0], tmp_path / "agent", tmp_path)
    env = Episode(plan, driver.spec, driver)
    policy = AsyncMock(
        return_value={
            "status": "completed",
            "output": [],
            "service_tier": served,
        }
    )
    end = asyncio.run(env.rollout(policy))
    path = tmp_path / "trace.json"
    Trace.capture(env).save(path)
    replay = Trace.load(path)
    assert list(replay.replay())[-1] == end
    summary = replay.summary()
    assert summary["status"] == "graded" and summary["reward"] == 0
    assert summary["evaluation"]["baseline_comparable"] is False
    assert summary["fast_served"] is (served == "fast")
    assert summary["family_export"] == "unavailable" and summary["native"] is None
    with pytest.raises(ValueError, match="evaluation"):
        replay.export(tmp_path / "training.jsonl")
    assert not (tmp_path / "training.jsonl").exists()


def install_synthetic_clis(tmp_path, job, status):
    package = tmp_path / "openclaw"
    exporter = tmp_path / "@openclaw/openclaw-atif"
    for path, name, pin, build, bin_name in (
        (package, "openclaw", job["package"], "build-info.json", "openclaw"),
        (
            exporter,
            "@openclaw/openclaw-atif",
            job.get("evaluation", {}).get("exporter"),
            "benchmark-build.json",
            "openclaw-atif",
        ),
    ):
        if pin is None:
            continue
        (path / "dist").mkdir(parents=True)
        metadata = {
            "name": name,
            "type": "module",
            "version": pin["version"],
            "bin": {bin_name: "dist/cli-main.js"},
        }
        (path / "package.json").write_text(json.dumps(metadata))
        record = {"version": pin["version"], "commit": pin["commit"]}
        if status == "wrong-build" and path == exporter:
            record["commit"] = "f" * 40
        (path / "dist" / build).write_text(json.dumps(record))
        shutil.copyfile(Path("tests/evaluation_cli.mjs"), path / "dist/cli-main.js")
    return package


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
    plan = Manifest.model_validate_json(Path("examples/practice.json").read_bytes())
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


@pytest.mark.parametrize("mode", [MODE, TASK_NATIVE_MODE])
@pytest.mark.parametrize("transport", ["buffered-responses-to-sse", "incremental-sse"])
def test_profile_builder_matches_the_independent_fixture(mode, transport):
    raw = evaluation()
    raw["evaluation"].update(mode=mode, transport=transport)
    expected = parse(raw)
    built = Manifest.terminal_bench(
        trials=expected.trials,
        mode=mode,
        transport=transport,
        requested="test-model",
        resolved=None,
    )
    assert built.model_dump_json() == expected.model_dump_json()
    assert built.digest == expected.digest
    with pytest.raises(ValidationError, match="training only"):
        built.with_trials(Manifest.practice().trial())

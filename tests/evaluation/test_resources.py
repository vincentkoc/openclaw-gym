"""Resource declarations and overrides across Harbor environments."""

import asyncio
import json
import shutil
from unittest.mock import AsyncMock

import pytest
from harbor.environments.docker.docker import DockerEnvironment
from harbor.environments.factory import EnvironmentFactory
from harbor.models.task.verifier_mode import resolve_verifier_environment_definition
from harbor.models.trial.config import ResourceMode
from harbor.publisher.packager import Packager
from harbor.trial.trial import Trial

from openclaw_gym.harbor import HarborDriver
from openclaw_gym.manifest import PRACTICE, Resources
from openclaw_gym.runtime import ObservedDocker, observe

from .fixtures import (
    MODE,
    TASK_NATIVE_MODE,
    evaluation,
    parse,
)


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

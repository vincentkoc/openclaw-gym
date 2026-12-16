"""Offline fixture contracts. Nothing in this file qualifies a native run."""

import asyncio
import json
import os
from argparse import Namespace
from hashlib import sha256
from pathlib import Path
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from harbor.environments.base import ExecResult
from harbor.environments.docker.docker import DockerEnvironment
from harbor.models.task.task import Task
from harbor.trial.trial import Trial

from openclaw_gym import _parity_server as peer
from openclaw_gym import native_parity as fixture
from openclaw_gym.accounting import Turn
from openclaw_gym.agent import PolicyAgent
from openclaw_gym.episode import Outcome
from openclaw_gym.gateway import ResponsesPolicy, UncertainResponse, _records, _relay
from openclaw_gym.harbor import HarborDriver
from openclaw_gym.manifest import (
    REFERENCE_EXPORTER,
    REFERENCE_LIMITS,
    REFERENCE_OPENCLAW,
)
from openclaw_gym.runtime import ComposeAck, ObservedDocker, compose_observer, observe
from openclaw_gym.trace import Environment, Trace

MODES = ("terminal-bench-2026-12-16", "terminal-bench-task-native-2026-12-16")


def test_wrong_tarball_rejected_before_any_run(tmp_path, monkeypatch):
    for key in list(os.environ):
        if key.startswith("OPENCLAW_GYM_TOKEN_") or key == "OPENAI_API_KEY":
            monkeypatch.delenv(key)
    package = tmp_path / "wrong.tgz"
    package.write_bytes(b"wrong bytes")
    output = tmp_path / "attempt"
    with pytest.raises(ValueError, match="openclaw package digest mismatch"):
        fixture.run(Namespace(package=package, exporter_package=package, output=output))
    assert not output.exists()


@pytest.mark.parametrize("mode", MODES)
def test_local_task_uses_the_selected_profile(tmp_path, mode):
    task, challenge = fixture.make_task(tmp_path)
    source = Task(task.path(tmp_path))
    assert (
        source.task_dir / "environment/challenge.txt"
    ).read_text() == challenge + "\n"
    verifier = task.verify(source)
    assert verifier and verifier.cpus == 1
    for name in ("roundtrip", "truncated"):
        plan = fixture.make_plan(task, name, mode=mode)
        plan.check_inputs(tmp_path)
        assert plan.split == "evaluation" and plan.incremental
        assert plan.evaluation and not plan.evaluation.baseline_comparable
        assert plan.evaluation.mode == mode
        assert plan.openclaw == REFERENCE_OPENCLAW
        assert plan.evaluation.exporter == REFERENCE_EXPORTER
        assert plan.node_version == "24.22.3" and plan.harbor == "0.27.0"
        assert plan.limits == REFERENCE_LIMITS
        assert (plan.model.thinking, plan.model.service_tier) == ("medium", "priority")
        (spec,) = plan.trials
        assert spec.task == task and task.source == "local"
        cfg = HarborDriver(plan, spec, Path("unused"), tmp_path, tmp_path).config()
        assert cfg.agent.import_path == "openclaw_gym.agent:PolicyAgent"
        assert cfg.agent.kwargs["disable_web_search"]
        assert cfg.environment.import_path == "openclaw_gym.runtime:ObservedDocker"
        assert (
            cfg.environment.override_cpus,
            cfg.environment.override_memory_mb,
            cfg.environment.override_gpus,
        ) == ((2, 4096, 0) if mode == MODES[0] else (None, None, None))

    async def inspect_trial():
        trial = await Trial.create(cfg)
        try:
            assert isinstance(trial.agent, PolicyAgent)
            assert type(trial.agent_environment) is ObservedDocker
            assert trial.agent_environment.session_id == f"{cfg.trial_name}__env"
            assert (
                trial._separate_verifier_session_id("trial")
                == f"{cfg.trial_name}__verifier__trial"
            )
            assert trial.task.name == task.name
        finally:
            trial._close_logger_handler()

    asyncio.run(inspect_trial())
    (source.task_dir / "environment/challenge.txt").write_text("changed")
    with pytest.raises(ValueError, match="digest"):
        plan.check_inputs(tmp_path)


def request(*items):
    return {
        "model": fixture.MODEL,
        "stream": True,
        "store": False,
        "reasoning": {"effort": "medium"},
        "service_tier": "priority",
        "max_output_tokens": 16384,
        "tools": [{"type": "function", "name": n} for n in ("read", "write")],
        "input": list(items),
    }


def result(name, text):
    return {"type": "function_call_output", "call_id": "call_" + name, "output": text}


def test_server_requires_the_real_read_result_before_issuing_write():
    challenge = "123456"
    read = peer.reply(request(), challenge, 1, False)["output"][0]
    assert read["name"] == "read" and json.loads(read["arguments"]) == {
        "path": "challenge.txt"
    }
    for item in (result("other", challenge), result("read", "wrong")):
        with pytest.raises(ValueError):
            peer.reply(request(item), challenge, 2, False)
    write = peer.reply(request(result("read", challenge + "\n")), challenge, 2, False)[
        "output"
    ][0]
    assert write["name"] == "write"
    assert json.loads(write["arguments"]) == {
        "path": "out/proof.txt",
        "content": challenge + "\n",
    }
    with pytest.raises(ValueError):
        peer.reply(request(result("read", challenge)), challenge, 3, False)
    with pytest.raises(ValueError):
        peer.reply(request(), challenge, 2, True)


def test_inline_native_tools_and_typed_read_output():
    data = request(result("read", [{"type": "input_text", "text": "abc\n"}]))
    data["input"].append({"type": "additional_tools", "tools": data.pop("tools")})
    assert peer.reply(data, "abc", 2, False)["output"][0]["name"] == "write"
    data["input"].pop()
    with pytest.raises(ValueError, match="missing native tool"):
        peer.reply(data, "abc", 2, False)


@pytest.mark.parametrize("truncated", [False, True])
def test_loopback_cannot_release_the_tail_without_a_compose_ack(truncated, monkeypatch):
    monkeypatch.setattr(peer, "ACK_TIMEOUT", 0.2)
    records = []

    async def consume(policy):
        async def capture(data, final):
            records.append((data, final))

        with pytest.raises(UncertainResponse):
            await policy.stream(request(), capture)

    with peer.serve("123456", truncated) as server:
        asyncio.run(consume(ResponsesPolicy(server.url)))
    assert records and not any(final for _, final in records)
    if truncated:
        assert b"response.output_text.delta" in records[-1][0]
        assert "✓".encode() in records[-1][0]
    else:
        assert b"response.function_call_arguments.delta" in records[-1][0]
    assert all(b"response.completed" not in raw for raw, _ in records)
    assert isinstance(server.error, TimeoutError)
    assert not server.deliveries
    assert compose_observer.get() is None


@pytest.mark.parametrize("truncated", [False, True])
def test_fixture_wire_survives_split_utf8_or_fails_mid_terminal(truncated):
    turn = 1 if truncated else 3
    data = request() if truncated else request(result("write", "written"))
    response = peer.reply(data, "123456", turn, truncated)
    prefix, delta, tail = peer.split_wire(response, truncated)
    boundary = delta.index("✓".encode()) + 1
    records = []

    async def chunks():
        yield prefix + delta[:boundary]
        yield delta[boundary:]
        yield tail

    async def capture(data, final):
        records.append((data, final))

    async def relay():
        return await _relay(_records(chunks()), capture)

    if truncated:
        assert tail.endswith(b"event: response.completed\ndata: {")
        with pytest.raises(UncertainResponse, match="truncated SSE event"):
            asyncio.run(relay())
    else:
        receipt, terminal = asyncio.run(relay())
        assert receipt == response and terminal.endswith(b"data: [DONE]\n\n")
    assert (delta, False) in records
    assert all(b"response.completed" not in raw and not final for raw, final in records)


def test_held_reservation_alone_cannot_pass_the_fixture(tmp_path):
    task, _ = fixture.make_task(tmp_path)
    plan = fixture.make_plan(task, "truncated")
    trace = Trace(
        schema_version="openclaw-gym/trace-v1",
        manifest=plan,
        manifest_digest=plan.digest,
        trial_id="truncated",
        attempt="offline",
        phase_ms={},
        elapsed_ms=1,
        family_export="unavailable",
        turns=(Turn(request=request(), requested_ms=0),),
        outcome=Outcome(status="policy_failed", error_type="UncertainResponse"),
    )
    assert trace.summary()["accounting"]["held_tokens"] == 1_066_384
    fixture._check_outcome(trace, True, 1)
    with pytest.raises(ValueError, match="full held reservation"):
        fixture._check_outcome(trace, True, 0)
    with pytest.raises(ValueError, match="full held reservation"):
        fixture._check_outcome(
            trace.model_copy(update={"outcome": Outcome(status="timeout")}), True, 1
        )
    with pytest.raises(ValueError, match="evaluation"):
        list(trace.transitions())
    with (
        peer.serve("123456", True) as server,
        pytest.raises(ValueError, match="causal"),
    ):
        server.evidence(trace)


def test_stale_unrelated_and_terminal_controls_cannot_release_the_gate(monkeypatch):
    monkeypatch.setattr(peer, "ACK_TIMEOUT", 0)
    digest = sha256(b"expected").hexdigest()
    # Deliberately invalid controls test the filter in isolation. No trial,
    # CLI, valid acknowledgement, HTTP completion or runtime receipt.
    with peer.serve("unused", False) as server:
        for fields in [
            (1, 4, False, digest, 5),
            (3, 3, False, digest, 5),
            (3, 4, True, digest, 5),
            (3, 4, False, "0" * 64, 5),
            (3, 4, False, digest, 1),
        ]:
            server.observe(ComposeAck("wrong", "absent", 0, *fields))
            with pytest.raises(TimeoutError):
                server.wait_for_delta(3, 4, b"expected", 2)
        assert not server.deliveries


@pytest.mark.parametrize("limits", ["1000000000 4294967296", "2000000000 2147483648"])
@pytest.mark.parametrize("mode", MODES)
def test_native_fixture_rejects_wrong_engine_limits(
    tmp_path, monkeypatch, limits, mode
):
    task, _ = fixture.make_task(tmp_path)
    plan = fixture.make_plan(task, "roundtrip", mode=mode)
    driver = HarborDriver(plan, plan.trials[0], Path("unused"), tmp_path, tmp_path)
    container = "1" * 64
    monkeypatch.setattr(DockerEnvironment, "start", AsyncMock())
    monkeypatch.setattr(
        ObservedDocker,
        "_run_docker_compose_command",
        AsyncMock(return_value=ExecResult(return_code=0, stdout=container)),
    )
    cfg = driver.config()
    inspect = AsyncMock(
        side_effect=[
            f"{container} sha256:{'2' * 64} true {cfg.trial_name}__env main",
            limits,
        ]
    )
    monkeypatch.setattr(ObservedDocker, "_observe", inspect)

    async def check():
        trial = await Trial.create(cfg)
        try:
            with observe(trial, plan, driver.runtimes), peer.serve("unused", False):
                with pytest.raises(RuntimeError, match="CPU or memory"):
                    await trial.agent_environment.start(False)
                assert driver.runtimes[0].container_id is None
                inspect.assert_awaited_with(
                    "container",
                    "inspect",
                    "--format",
                    "{{.HostConfig.NanoCpus}} {{.HostConfig.Memory}}",
                    container,
                )
        finally:
            trial._close_logger_handler()

    asyncio.run(check())


@pytest.mark.parametrize("mode", MODES)
def test_cleanup_requires_both_owned_projects_and_no_staging(tmp_path, mode):
    task, _ = fixture.make_task(tmp_path)
    plan = fixture.make_plan(task, "truncated", mode=mode)
    verifier_resources = task.verify(Task(task.path(tmp_path)))
    assert verifier_resources and verifier_resources.cpus == 1
    agent, verifier = (
        Environment(
            project="example__" + name,
            resources=task.resources,
            container_id=digit * 64,
            image_id="sha256:" + "a" * 64,
            containers_removed=True,
            project_removed=True,
        )
        for name, digit in (("env", "1"), ("verifier__trial", "2"))
    )
    if mode == MODES[1]:
        verifier = verifier.model_copy(update={"resources": verifier_resources})
    trace = Trace(
        schema_version="openclaw-gym/trace-v1",
        manifest=plan,
        manifest_digest=plan.digest,
        trial_id="truncated",
        attempt="example",
        harbor_trial_id=uuid4(),
        phase_ms={},
        elapsed_ms=0,
        family_export="unavailable",
        turns=(),
        outcome=Outcome(status="setup_failed"),
        environments=(agent, verifier),
    )
    fixture._check_projects(trace, plan, tmp_path, verifier_resources)
    for change in (
        {"project": "another__verifier__trial"},
        {"project_removed": None},
        {"containers_removed": False},
        {"container_id": agent.container_id},
        {"resources": verifier.resources.model_copy(update={"cpus": 3})},
    ):
        bad = trace.model_copy(
            update={"environments": (agent, verifier.model_copy(update=change))}
        )
        with pytest.raises(ValueError, match="cleanup"):
            fixture._check_projects(bad, plan, tmp_path, verifier_resources)
    (tmp_path / ".verifier-artifacts-test").mkdir()
    with pytest.raises(ValueError, match="cleanup"):
        fixture._check_projects(trace, plan, tmp_path, verifier_resources)

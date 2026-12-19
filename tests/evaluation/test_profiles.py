"""Frozen inputs, command validation and evidence on replay."""

import asyncio
import json
import subprocess
from contextlib import asynccontextmanager
from pathlib import Path
from unittest.mock import AsyncMock

import httpx
import pytest
from pydantic import ValidationError

from openclaw_gym.episode import Episode, Outcome
from openclaw_gym.gateway import ResponsesPolicy
from openclaw_gym.harbor import HarborDriver
from openclaw_gym.manifest import Manifest
from openclaw_gym.trace import Trace

from .fixtures import (
    MODE,
    TASK_NATIVE_MODE,
    evaluation,
    parse,
    terminal,
)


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
        ("workspace_tools", ["read"]),
        ("artifact_transfer", None),
        ("model.thinking", "low"),
        ("model.provider", "fixture"),
        ("model.action_format", "ollama-json-v1"),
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
            with pytest.raises(ValidationError, match="2 CPUs.*4096 MiB.*task-native"):
                parse(raw)
    raw = plan.model_dump(mode="json")
    raw["trials"][0]["task"]["resources"]["gpus"] = 1
    with pytest.raises(ValidationError):
        parse(raw)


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
            "id": "scripted-answer",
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
    assert summary["accounting"]["held_tokens"] == 1_066_384
    assert summary["evaluation"]["baseline_comparable"] is False
    assert summary["fast_served"] is (served == "fast")
    assert summary["family_export"] == "unavailable" and summary["native"] is None
    with pytest.raises(ValueError, match="evaluation"):
        replay.export(tmp_path / "training.jsonl")
    assert not (tmp_path / "training.jsonl").exists()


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


@pytest.mark.parametrize("transport", ["buffered-responses-to-sse", "incremental-sse"])
def test_replay_rechecks_every_gateway_receipt(tmp_path, monkeypatch, transport):
    raw = evaluation()
    raw["evaluation"]["transport"] = transport
    plan = parse(raw)
    replies = iter((terminal(1), terminal(2)))

    @asynccontextmanager
    async def gateway(self, request):
        yield httpx.Response(
            200, headers={"Content-Type": "text/event-stream"}, content=next(replies)
        )

    class Graded(HarborDriver):
        async def __call__(self, decide):
            self.private = tmp_path / "attempt"
            request = {
                "model": "test-model",
                "reasoning": {"effort": "medium"},
                "stream": True,
            }
            for _ in range(2):
                if plan.incremental:
                    await decide(request, send=AsyncMock())
                else:
                    await decide(request)
            return Outcome(status="graded", rewards={"reward": 1}, reward_valid=True)

    monkeypatch.setattr(ResponsesPolicy, "_request", gateway)
    env = Episode(plan, plan.trial(), Graded(plan, plan.trial(), tmp_path, tmp_path))
    end = asyncio.run(env.rollout(ResponsesPolicy("http://127.0.0.1/responses")))
    assert end.terminated
    path = tmp_path / "trace.json"
    Trace.capture(env).save(path)
    trace = Trace.load(path)
    assert trace.summary()["accounting"]["charged_tokens"] == 20
    stripped = trace.model_dump(mode="json")
    for turn in stripped["turns"]:
        turn["response"] = {"status": "completed", "output": []}
    with pytest.raises(ValidationError, match="receipt"):
        Trace.model_validate_json(json.dumps(stripped))

    # Older buffered traces have no explicit gateway marker.
    for change in (
        {"id": "resp_1"},
        {"usage": None},
        {
            "usage": {
                "input_tokens": 3,
                "output_tokens": 7,
                "output_tokens_details": {"reasoning_tokens": 8},
            }
        },
    ):
        data = trace.model_dump(mode="json")
        data.pop("gateway_receipts", None)
        data["turns"][1]["response"].update(change)
        with pytest.raises(ValidationError, match="duplicate|receipt|usage"):
            Trace.model_validate_json(json.dumps(data))

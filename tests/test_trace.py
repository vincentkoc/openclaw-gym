import asyncio
import json

import pytest
from pydantic import ValidationError

from openclaw_gym.accounting import Turn
from openclaw_gym.episode import Episode, Outcome
from openclaw_gym.harbor import HarborDriver
from openclaw_gym.manifest import Manifest
from openclaw_gym.timing import read_events
from openclaw_gym.trace import Trace

PLAN = Manifest.practice()
REQUEST = {
    "model": PLAN.model.requested,
    "max_output_tokens": 1024,
    "input": [{"type": "additional_tools", "tools": [{"name": "read"}]}],
}
RESPONSE = {
    "id": "resp_test",
    "model": PLAN.model.resolved,
    "output": [],
    "status": "completed",
}


def example(plan=PLAN):
    return Trace(
        schema_version="openclaw-gym/trace-v1",
        manifest=plan,
        manifest_digest=plan.digest,
        trial_id=plan.trials[0].id,
        attempt="gym-example",
        phase_ms={},
        elapsed_ms=41,
        turns=(
            Turn(request=REQUEST, requested_ms=2, response=RESPONSE, answered_ms=5),
            Turn(
                request=dict(REQUEST, input=["private" * 200_000]),
                requested_ms=10,
                response=dict(RESPONSE, id="resp_last"),
                answered_ms=25,
            ),
        ),
        outcome=Outcome(
            status="graded", rewards={"reward": 0, "aux": 2}, reward_valid=True
        ),
    )


def test_private_roundtrip_offline_replay_and_export(tmp_path):
    trace = example()
    path = tmp_path / "episode.json"
    trace.save(path)
    assert path.stat().st_mode & 0o777 == 0o600
    with pytest.raises(FileExistsError):
        trace.save(path)
    loaded = Trace.load(path)
    assert loaded == trace
    initial, step, end = loaded.replay()
    assert initial.observation == REQUEST
    assert step.observation and len(step.observation["input"][0]) == 1_400_000
    assert not initial.done and not step.done
    assert loaded.final == end and end.done
    assert end.reward == 0 and end.terminated and not end.truncated
    assert end.info and end.info.rewards == {"reward": 0, "aux": 2}
    step.observation.clear()
    dest = tmp_path / "training.jsonl"
    assert loaded.export(dest) == 2
    assert dest.stat().st_mode & 0o777 == 0o600
    first, second = map(json.loads, dest.read_text().splitlines())
    assert first["observation"] == REQUEST and first["action"] == RESPONSE
    assert not first["terminated"] and first["reward"] == 0
    assert first["next_observation"] == second["observation"] == trace.turns[1].request
    assert second["next_observation"] is None and second["terminated"]
    assert second["episode"]["summary"] == trace.summary()
    assert second["episode"]["model"] == PLAN.model.model_dump()
    assert second["usage"]["input"] is None
    with pytest.raises(FileExistsError):
        loaded.export(dest)
    summary = json.dumps(loaded.summary())
    for hidden in ("private", "additional_tools", "resp_test", "fruit-counter", "aux"):
        assert hidden not in summary


def test_closing_a_partial_exchange_exports_no_invented_action(tmp_path):
    payload = example().model_dump(mode="json")
    payload["turns"][1].update(response=None, answered_ms=None)
    payload["outcome"] = {"status": "cancelled"}
    trace = Trace.model_validate_json(json.dumps(payload))
    (row,) = trace.transitions()
    assert row["next_observation"] == trace.turns[1].request
    assert row["reward"] is None and row["truncated"] and not row["terminated"]
    assert trace.summary()["accounting"]["responses"] == 1
    assert trace.export(tmp_path / "partial.jsonl") == 1


def test_training_consumers_cannot_rewrite_the_next_row_or_replayed_grade():
    trace = example()
    before = trace.model_dump_json()
    first, second = trace.transitions()
    first["observation"]["input"].clear()
    first["action"]["output"].append({"type": "message"})
    first["next_observation"]["input"].clear()
    second["episode"]["summary"]["phase_ms"]["verifier"] = 999
    end = list(trace.replay())[-1]
    assert end.info and end.info.rewards
    end.info.rewards["reward"] = 42
    assert second["observation"]["input"]
    assert trace.model_dump_json() == before
    assert list(trace.replay())[-1].reward == 0


@pytest.mark.parametrize("fault", ["duplicate", "reasoning", "cache"])
def test_old_conflicting_receipts_replay_but_never_enter_training(tmp_path, fault):
    from openclaw_gym.huggingface import as_dataset

    data = example().model_dump(mode="json")
    first, second = [turn["response"] for turn in data["turns"]]
    for response in (first, second):
        response["usage"] = {"input_tokens": 20, "output_tokens": 3}
    clean = Trace.model_validate_json(json.dumps(data))
    assert len(list(clean.transitions())) == 2
    if fault == "duplicate":
        second["id"] = first["id"]
    elif fault == "reasoning":
        second["usage"]["output_tokens_details"] = {"reasoning_tokens": 4}
    else:
        second["usage"]["input_tokens_details"] = {"cached_tokens": True}

    trace = Trace.model_validate_json(json.dumps(data))
    assert list(trace.replay())[-1].terminated
    path = tmp_path / "rows.jsonl"
    with pytest.raises(ValueError, match="duplicate|usage"):
        trace.export(path)
    assert not path.exists()
    with pytest.raises(ValueError, match="duplicate|usage"):
        as_dataset([clean, trace])


def test_export_rechecks_mutable_gateway_payloads_before_yielding():
    data = example().model_dump(mode="json")
    data["gateway_receipts"] = True
    for turn in data["turns"]:
        turn["response"].update(
            service_tier="default", usage={"input_tokens": 20, "output_tokens": 3}
        )
    trace = Trace.model_validate_json(json.dumps(data))
    response = trace.turns[1].response
    assert response is not None
    response["id"] = "resp_test"
    with pytest.raises(ValueError, match="duplicate"):
        next(trace.transitions())


def test_grade_without_a_decision_stays_replayable_and_unscored(tmp_path):
    class Empty(HarborDriver):
        async def __call__(self, decide):
            self.private = tmp_path / "attempt"
            return Outcome(status="graded", rewards={"reward": 1}, reward_valid=True)

    driver = Empty(PLAN, PLAN.trials[0], tmp_path, tmp_path)
    env = Episode(PLAN, PLAN.trials[0], driver)
    end = asyncio.run(env.reset())
    assert end.truncated and not end.terminated and end.reward is None
    assert end.info and end.info.rewards == {"reward": 1}
    trace = Trace.capture(env)
    assert list(trace.replay()) == [end]
    assert list(trace.transitions()) == []


def test_real_setup_failure_has_replay_but_no_training_rows(tmp_path):
    driver = HarborDriver(PLAN, PLAN.trials[0], tmp_path / "missing", tmp_path / "runs")
    env = Episode(PLAN, PLAN.trials[0], driver)
    with pytest.raises(ValueError, match="finished"):
        Trace.capture(env)
    end = asyncio.run(env.reset())
    trace = Trace.capture(env)
    assert list(trace.replay()) == [end] and end.truncated
    assert trace.summary()["native"] is None
    with pytest.raises(ValueError, match="no submitted"):
        trace.export(tmp_path / "empty")
    assert not (tmp_path / "empty").exists()


def test_evaluation_replays_but_cannot_create_a_training_file(tmp_path):
    data = json.loads(PLAN.model_dump_json())
    data["split"] = "evaluation"
    data["trials"][0]["task"].update(name="benchmark/test", source="registry")
    trace = example(Manifest.model_validate_json(json.dumps(data)))
    assert list(trace.replay())[-1].terminated
    with pytest.raises(ValueError, match="evaluation"):
        list(trace.transitions())
    with pytest.raises(ValueError, match="evaluation"):
        trace.export(tmp_path / "held-out")
    assert not (tmp_path / "held-out").exists()


@pytest.mark.parametrize(
    "field", ["timing", "missing", "identity", "model", "outcome", "budget"]
)
def test_inconsistent_trace_is_rejected(field):
    data = example().model_dump(mode="json")
    if field == "timing":
        data["turns"][0]["answered_ms"] = 11
    elif field == "missing":
        data["turns"][-1].update(response=None, answered_ms=None)
    elif field == "identity":
        data["manifest"]["trials"][0]["id"] = "other"
    elif field == "model":
        data["turns"][0]["request"]["model"] = "other"
    elif field == "outcome":
        data["turns"][1]["response"]["status"] = "incomplete"
    else:
        data["turns"][0]["response"]["usage"] = {"output_tokens": 1025}
    with pytest.raises(ValidationError):
        Trace.model_validate_json(json.dumps(data))


def test_timing_is_carried_in_terminal_transition(tmp_path):
    events = tmp_path / "events.jsonl"
    event = {
        "type": "tool.call",
        "source": "runtime",
        "sessionId": "session",
        "traceId": "trace",
        "runId": "run",
        "ts": "2025-01-01T12:00:00Z",
        "data": {"toolCallId": "inner", "name": "read"},
    }
    events.write_text(json.dumps(event) + "\n")
    trace = example().model_copy(update={"native": read_events(events)})
    first, last = trace.transitions()
    assert "episode" not in first
    assert last["episode"]["tools"][0]["call_id"] == "inner"
    assert last["episode"]["tools"][0]["returned_at"] is None
    assert last["episode"]["summary"]["native"]["missing_results"] == 1


def test_huggingface_roundtrip_preserves_native_payloads_and_episode(tmp_path):
    import subprocess

    from datasets import Dataset, load_from_disk

    trace = example()
    path = tmp_path / "source.json"
    trace.save(path)
    output = tmp_path / "training"
    args = [
        "openclaw-gym",
        "export",
        str(path),
        "--format",
        "huggingface",
        "--output",
        str(output),
    ]
    result = subprocess.run(args, check=True, capture_output=True, text=True)
    assert json.loads(result.stdout) == {"transitions": 2}
    assert output.stat().st_mode & 0o777 == 0o700
    assert all(f.stat().st_mode & 0o077 == 0 for f in output.iterdir())
    again = subprocess.run(args, check=False, capture_output=True, text=True)
    assert again.returncode == 2 and "already exists" in again.stderr
    dataset = load_from_disk(str(output))
    assert isinstance(dataset, Dataset)
    assert str(dataset.split) == "train"
    expected = [{"episode": None, **row} for row in trace.transitions()]
    assert list(dataset) == expected


def test_huggingface_keeps_unknown_rewards_and_usage_and_rejects_evaluation(tmp_path):
    from openclaw_gym.huggingface import as_dataset, save_dataset

    data = json.loads(example().model_dump_json())
    data["attempt"] = "partial"
    data["turns"][1].update(response=None, answered_ms=None)
    data["outcome"] = {"status": "cancelled"}
    partial = Trace.model_validate_json(json.dumps(data))
    dataset = as_dataset([example(), partial])
    assert len(dataset) == 3 and dataset.cache_files == []
    assert dataset[2] == next(partial.transitions())
    assert dataset[2]["reward"] is None and dataset[2]["truncated"]
    assert dataset[2]["usage"]["input"] is None
    assert dataset[1]["reward"] == 0.0 and dataset[1]["terminated"]

    plan = json.loads(PLAN.model_dump_json())
    plan["split"] = "evaluation"
    plan["trials"][0]["task"].update(name="benchmark/test", source="registry")
    held = example(Manifest.model_validate_json(json.dumps(plan)))
    with pytest.raises(ValueError, match="evaluation"):
        save_dataset([partial, held], tmp_path / "denied")
    with pytest.raises(ValueError, match="no submitted"):
        save_dataset([], tmp_path / "empty")
    assert not list(tmp_path.iterdir())

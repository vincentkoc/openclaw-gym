import json
import subprocess
from pathlib import Path

from openclaw_gym.accounting import Turn
from openclaw_gym.episode import Outcome
from openclaw_gym.manifest import Manifest
from openclaw_gym.trace import Trace

EXAMPLE = Path("examples/practice.json")


def cli(*args):
    return subprocess.run(
        ["openclaw-gym", *args], check=False, capture_output=True, text=True, timeout=60
    )


def test_cli_setup_failure_keeps_trial_order_and_refuses_reuse(tmp_path):
    manifest = tmp_path / "plan.json"
    data = json.loads(EXAMPLE.read_text())
    data["trials"].append(dict(data["trials"][0], id="a"))
    manifest.write_text(json.dumps(data))
    run = tmp_path / "run"
    args = ("run", manifest, "--package", tmp_path / "missing.tgz", "--output", run)
    result = cli(*args)
    assert result.returncode == 1
    rows = [json.loads(line) for line in result.stdout.splitlines()]
    assert [row["trial"] for row in rows] == ["practice-1", "a"]
    assert [row["trace"] for row in rows] == ["0001.json", "0002.json"]
    assert all(
        row["status"] == "setup_failed" and row["reward"] is None for row in rows
    )
    assert run.stat().st_mode & 0o777 == 0o700
    assert "missing.tgz" not in result.stdout
    trace = run / "0001.json"
    original = trace.read_bytes()
    assert cli(*args).returncode == 2
    assert trace.read_bytes() == original
    replay = cli("replay", trace)
    assert replay.returncode == 0 and json.loads(replay.stdout)["frames"] == 1
    assert cli("export", trace, "--output", run / "empty.jsonl").returncode == 2
    assert not (run / "empty.jsonl").exists()


def test_cli_offline_replay_and_training_export_keep_data_private(tmp_path):
    plan = Manifest.model_validate_json(EXAMPLE.read_bytes())
    turn = Turn(
        request={
            "model": plan.model.requested,
            "max_output_tokens": 100,
            "input": "private input",
        },
        response={
            "status": "completed",
            "model": plan.model.resolved,
            "output": [{"text": "private response"}],
        },
        requested_ms=1,
        answered_ms=2,
    )
    trace = Trace(
        schema_version="openclaw-gym/trace-v1",
        manifest=plan,
        manifest_digest=plan.digest,
        trial_id=plan.trials[0].id,
        attempt="test",
        phase_ms={},
        elapsed_ms=3,
        turns=(turn,),
        outcome=Outcome(status="graded", reward_valid=True, rewards={"reward": 1.0}),
    )
    src = tmp_path / "trace.json"
    trace.save(src)
    out = tmp_path / "rows.jsonl"
    replay = cli("replay", src)
    export = cli("export", src, "--output", out)
    assert replay.returncode == export.returncode == 0
    assert json.loads(replay.stdout) == {"frames": 2, **trace.summary()}
    assert json.loads(export.stdout) == {"transitions": 1}
    assert "private" not in replay.stdout + export.stdout
    assert json.loads(out.read_text())["action"] == turn.response


def test_an_evaluation_model_cannot_be_silently_replaced_by_fixture(tmp_path):
    manifest = tmp_path / "plan.json"
    data = json.loads(EXAMPLE.read_text())
    data["model"].update(provider="trainer", resolved=None)
    manifest.write_text(json.dumps(data))
    out = tmp_path / "out"
    assert (
        cli(
            "run", manifest, "--package", tmp_path / "unused", "--output", out
        ).returncode
        == 2
    )
    assert not out.exists()

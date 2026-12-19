import json
import shutil
import subprocess
import sys
from pathlib import Path

import yaml
from harbor.publisher.packager import Packager

from openclaw_gym.accounting import Turn
from openclaw_gym.episode import Outcome
from openclaw_gym.manifest import PRACTICE, Manifest
from openclaw_gym.trace import Trace

from . import EXAMPLE
from .evaluation.fixtures import evaluation


def cli(*args):
    return subprocess.run(
        ["openclaw-gym", *args], check=False, capture_output=True, text=True, timeout=60
    )


def test_installed_skill_is_self_contained_and_runs_its_gymnasium_example(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    path = cli("skill", "--path")
    guide = cli("skill")
    assert path.returncode == guide.returncode == 0, path.stderr + guide.stderr
    directory = Path(path.stdout.strip())
    assert directory.is_absolute()
    assert guide.stdout == (directory / "SKILL.md").read_text(encoding="utf-8")
    _, header, body = guide.stdout.split("---\n", 2)
    skill = yaml.safe_load(header)
    assert skill["name"] == directory.name == "openclaw-gym"
    assert skill["metadata"]["openclaw"]["requires"]["bins"] == ["openclaw-gym"]

    example = body.split("```python\n", 1)[1].split("\n```", 1)[0]
    result = subprocess.check_output(
        [sys.executable, "-c", example], text=True, timeout=30
    )
    assert result.strip() == "graded 1.0"
    assert not list(tmp_path.iterdir())


def test_installed_demo_shows_the_write_and_reward_without_creating_files(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    for args, count, reward in [((), 3, 1.0), (("--count", "0"), 0, 0.0)]:
        result = cli("demo", *args)
        assert result.returncode == 0, result.stderr
        assert result.stdout.splitlines() == [
            "read fruit.txt -> pear, lime, pear, kiwi, pear",
            f"write out/count.txt -> {count}",
            f"simulated reward {reward}",
        ]
    assert not list(tmp_path.iterdir())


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
    plan = Manifest.load(EXAMPLE)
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


def test_resolve_registry_uses_harbor_cache_and_rehashes_task(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    source = shutil.copytree(PRACTICE, tmp_path / "source")
    config = source / "task.toml"
    name = "example/synthetic"
    config.write_text(
        config.read_text()
        .replace("openclaw-gym/fruit-count", name)
        .replace("[verifier]", '[verifier]\nenvironment_mode = "separate"')
        + "\n[verifier.environment]\ncpus=1\nmemory_mb=4096\nstorage_mb=10240\ngpus=0\n"
    )
    digest, _ = Packager.compute_content_hash(source)
    cache = tmp_path / ".cache/harbor/tasks/packages" / name / digest
    cache.parent.mkdir(parents=True)
    source.rename(cache)
    data = json.loads(EXAMPLE.read_text())
    data["split"] = "evaluation"
    data["model"].update(provider="local", resolved=None)
    data["trials"][0]["task"].update(
        source="registry", name=name, digest="sha256:" + digest
    )
    data["trials"].append(dict(data["trials"][0], id="repeat"))
    file = tmp_path / "plan.json"
    file.write_text(json.dumps(data))
    checked = cli("validate", file)
    assert checked.returncode == 0
    assert json.loads(checked.stdout)["pending_registry_tasks"] == [
        "practice-1",
        "repeat",
    ]
    checked = cli("validate", file, "--resolve-tasks")
    assert checked.returncode == 0, checked.stderr
    result = json.loads(checked.stdout)
    assert not result["pending_registry_tasks"]
    assert [
        (row["trial"], row["digest"], row["verifier_resources"]["cpus"])
        for row in result["resolved_registry_tasks"]
    ] == [("practice-1", "sha256:" + digest, 1), ("repeat", "sha256:" + digest, 1)]
    assert str(tmp_path) not in checked.stdout
    assert "effective_verifier_resources" not in result["resolved_registry_tasks"][0]

    frozen = evaluation()
    frozen["trials"][0]["task"]["digest"] = "sha256:" + digest
    profile = tmp_path / "frozen.json"
    profile.write_text(json.dumps(frozen))
    checked = cli("validate", profile, "--resolve-tasks")
    assert checked.returncode == 0, checked.stderr
    (row,) = json.loads(checked.stdout)["resolved_registry_tasks"]
    assert row["verifier_resources"]["cpus"] == 1
    assert row["agent_resources"] == row["effective_agent_resources"]
    assert row["effective_verifier_resources"] == {
        **row["verifier_resources"],
        "cpus": 2,
    }

    frozen["evaluation"]["mode"] = "terminal-bench-task-native-2026-12-16"
    profile.write_text(json.dumps(frozen))
    checked = cli("validate", profile, "--resolve-tasks")
    assert checked.returncode == 0, checked.stderr
    (row,) = json.loads(checked.stdout)["resolved_registry_tasks"]
    assert row["effective_agent_resources"] == row["agent_resources"]
    assert row["effective_verifier_resources"] == row["verifier_resources"]

    (cache / "instruction.md").write_text("changed")
    rejected = cli("validate", file, "--resolve-tasks")
    assert rejected.returncode == 2 and "digest mismatch" in rejected.stderr
    assert not rejected.stdout

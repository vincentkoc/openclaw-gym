"""Public ShellBench admission with a tiny, synthetic release. Never run a task."""

import asyncio
import hashlib
import json
import sys
from unittest.mock import Mock

import pytest
from harbor.trial.trial import Trial

from openclaw_gym import shellbench
from openclaw_gym.cli import main
from openclaw_gym.harbor import HarborDriver
from openclaw_gym.manifest import Manifest, Resources, TrialSpec
from openclaw_gym.runtime import ObservedDocker

from .evaluation.fixtures import evaluation, parse

SLUG = "synthetic-inventory"
ALLOCATION = Resources(cpus=2, memory_mb=4096, storage_mb=8192, gpus=0)


def release(root, monkeypatch, *, legacy=False, slug=SLUG):
    config = """schema_version = "1.4"
[task]
name = "example/inventory"
version = "1.0.0"
[environment]
cpus = 2
memory_mb = 4096
storage_mb = 8192
"""
    if legacy:
        config = """[verifier.env]
AGENT_JUDGE_API_KEY = "${AGENT_JUDGE_API_KEY}"
"""
    files = {
        "task.toml": config,
        "instruction.md": "Check the inventory.",
        "tests/test.sh": "#!/bin/sh\nexit 1\n",
        "environment/Dockerfile": "FROM scratch\n",
    }
    modes = {f"{slug}/{p}": p == "tests/test.sh" for p in files}
    content = {f"tasks/{slug}/{p}": text for p, text in files.items()}
    content["task-modes.json"] = json.dumps(modes)
    inventory = {}
    for name, text in content.items():
        path = root / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(text)
        inventory[name] = {"sha256": hashlib.sha256(text.encode()).hexdigest()}
    metadata = json.dumps({"files": inventory}).encode()
    (root / "release.json").write_bytes(metadata)
    monkeypatch.setattr(
        shellbench, "RELEASE_SHA256", hashlib.sha256(metadata).hexdigest()
    )
    return root


def general_plan():
    raw = evaluation()
    del raw["evaluation"]
    return parse(raw)


def test_pinned_public_download_preserves_task_and_evaluation_contract(
    tmp_path, monkeypatch
):
    import huggingface_hub

    snapshot = release(tmp_path / "snapshot", monkeypatch)
    source = snapshot / "tasks" / SLUG
    (source / "other.txt").write_text("unlisted")
    download = Mock(return_value=str(snapshot))
    monkeypatch.setattr(huggingface_hub, "snapshot_download", download)
    base = general_plan()
    out = tmp_path / "out"
    report = shellbench.prepare(SLUG, out, plan=base)
    download.assert_called_once_with(
        repo_id="OpenClaw/ShellBench",
        repo_type="dataset",
        revision="e823fefcd509c7767df7f63b4733b9fb3df1b5aa",
        token=False,
        allow_patterns=["release.json", "task-modes.json", f"tasks/{SLUG}/*"],
    )
    assert report["split"] == "evaluation" and report["task_files"] == 4
    assert report["task"] == SLUG and report["resources"] == ALLOCATION.model_dump()
    assert report["judge_variables"] == []
    task = out / "tasks" / SLUG
    assert out.stat().st_mode & 0o777 == 0o700
    assert (task / "tests").stat().st_mode & 0o777 == 0o755
    assert not (task / "other.txt").exists()
    assert (task / "task.toml").read_bytes() == (source / "task.toml").read_bytes()
    assert (task / "tests/test.sh").stat().st_mode & 0o777 == 0o755
    assert (task / "instruction.md").stat().st_mode & 0o777 == 0o644
    assert not (source / "tests/test.sh").stat().st_mode & 0o111
    trial = TrialSpec.model_validate_json((out / "trial.json").read_bytes())
    plan = Manifest.load(out / "evaluation.json")
    assert plan == base.with_trials(trial)
    assert trial.task.resources == ALLOCATION
    assert trial.task.source == "shellbench"
    assert trial.task.digest == report["task_digest"]
    plan.check_inputs(out / "tasks")
    wrong_metric = trial.task.model_copy(update={"reward_key": "other"})
    with pytest.raises(ValueError, match="trial does not match"):
        base.with_trials(TrialSpec(id=SLUG, task=wrong_metric)).check_inputs(
            out / "tasks"
        )
    with pytest.raises(ValueError, match="evaluation only"):
        Manifest.practice().with_trials(trial)
    with pytest.raises(ValueError, match="general evaluation"):
        parse(evaluation()).with_trials(trial)
    with pytest.raises(FileExistsError):
        shellbench.prepare(SLUG, out)
    download.assert_called_once()


def test_legacy_cli_respects_explicit_budget_in_native_harbor(
    tmp_path, monkeypatch, capsys
):
    snapshot = release(tmp_path / "snapshot", monkeypatch, legacy=True)
    monkeypatch.setenv("AGENT_JUDGE_API_KEY", "synthetic-sentinel")
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="--resources"):
        shellbench.prepare(SLUG, out, snapshot=snapshot)
    assert not out.exists()
    plan_path = tmp_path / "plan.json"
    general_plan().save(plan_path)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "openclaw-gym",
            "hf",
            "shellbench",
            "--task",
            SLUG,
            "--snapshot",
            str(snapshot),
            "--resources",
            "2",
            "4096",
            "8192",
            "--plan",
            str(plan_path),
            "--output",
            str(out),
        ],
    )
    main()
    report = json.loads(capsys.readouterr().out)
    assert report["judge_variables"] == ["AGENT_JUDGE_API_KEY"]
    assert "synthetic-sentinel" not in json.dumps(report)
    plan = Manifest.load(out / "evaluation.json")
    plan.check_inputs(out / "tasks")
    driver = HarborDriver(
        plan, plan.trial(), tmp_path / "unused", tmp_path, out / "tasks"
    )
    assert plan.trial().task.resources == ALLOCATION

    async def check_compose():
        # Only generate the native resource file. Never start Docker.
        trial = await Trial.create(driver.config())
        env = trial.agent_environment
        assert isinstance(env, ObservedDocker)
        try:
            assert Resources.declared(env.task_env_config) == ALLOCATION
            path = await env._write_resources_compose_file()
            service = json.loads(path.read_bytes())["services"]["main"]
            assert service == {"cpus": 2, "mem_limit": "4096m"}
        finally:
            env._cleanup_resources_compose_file()
            trial._close_logger_handler()

    asyncio.run(check_compose())
    plan.check_inputs(out / "tasks")


def test_reject_unsafe_or_incompatible_requests_before_download(tmp_path, monkeypatch):
    import huggingface_hub

    download = Mock(side_effect=AssertionError)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", download)
    out = tmp_path / "out"
    for name in ("../escape", "*", "other/task"):
        with pytest.raises(ValueError, match="directory name"):
            shellbench.prepare(name, out)
    for plan in (Manifest.practice(), parse(evaluation())):
        with pytest.raises(ValueError, match="general evaluation"):
            shellbench.prepare(SLUG, out, plan=plan)
    download.assert_not_called()
    snapshot = release(tmp_path / "snapshot", monkeypatch)
    with pytest.raises(ValueError, match="unknown public"):
        shellbench.prepare("unlisted", out, snapshot=snapshot)
    with pytest.raises(ValueError, match="conflicts"):
        shellbench.prepare(
            SLUG,
            out,
            snapshot=snapshot,
            resources=ALLOCATION.model_copy(update={"cpus": 1.0}),
        )
    assert not out.exists()


@pytest.mark.parametrize(
    "name", ["release.json", "task-modes.json", f"tasks/{SLUG}/tests/test.sh"]
)
def test_drift_rejected_before_writing_or_using_a_plan(tmp_path, monkeypatch, name):
    snapshot = release(tmp_path / "snapshot", monkeypatch)
    staged = tmp_path / "staged"
    shellbench.prepare(SLUG, staged, snapshot=snapshot, plan=general_plan())
    for root in (snapshot, staged):
        (root / name).write_bytes(b"drift")
    with pytest.raises(ValueError, match="ShellBench"):
        shellbench.prepare(SLUG, tmp_path / "bad", snapshot=snapshot)
    assert not (tmp_path / "bad").exists()
    with pytest.raises(ValueError, match="ShellBench"):
        Manifest.load(staged / "evaluation.json").check_inputs(staged / "tasks")


def test_recheck_staged_modes_and_unlisted_files(tmp_path, monkeypatch):
    snapshot = release(tmp_path / "snapshot", monkeypatch)
    out = tmp_path / "out"
    shellbench.prepare(SLUG, out, snapshot=snapshot)
    assert not (out / "evaluation.json").exists()
    trial = TrialSpec.model_validate_json((out / "trial.json").read_bytes())
    plan = general_plan().with_trials(trial)
    script = out / "tasks" / SLUG / "tests/test.sh"
    script.chmod(0o644)
    with pytest.raises(ValueError, match="mode"):
        plan.check_inputs(out / "tasks")
    script.chmod(0o755)
    script.parent.chmod(0o700)
    with pytest.raises(ValueError, match="mode"):
        plan.check_inputs(out / "tasks")
    script.parent.chmod(0o755)
    (script.parent / "extra").write_text("drift")
    with pytest.raises(ValueError, match="extra"):
        plan.check_inputs(out / "tasks")

"""Load only the files we intend to distribute, through the actual consumers."""

import asyncio
import json
import subprocess
import sys
from importlib.metadata import distribution, version
from pathlib import Path

import pytest
from datasets import load_dataset
from harbor.models.job.config import DatasetConfig
from harbor.models.registry import Registry
from harbor.models.task.task import Task
from huggingface_hub import DatasetCard, SpaceCard
from openenv.harbor.tasks import resolve_task_dirs

from openclaw_gym.examples import sqlite
from openclaw_gym.hub import export_bundle, load_practice, validate_space
from openclaw_gym.manifest import Manifest


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    root = tmp_path_factory.mktemp("fresh")
    (root / "private.jsonl").write_text("unrelated data")
    proc = subprocess.run(
        [sys.executable, "-m", "openclaw_gym", "hf", "bundle", "--output", "hub"],
        cwd=root,
        text=True,
        capture_output=True,
        timeout=60,
        check=True,
    )
    assert json.loads(proc.stdout) == {"tasks": 2, "episodes": 20, "transitions": 60}
    output = root / "hub"
    assert {p.name for p in output.iterdir()} == {"space", "environment", "transitions"}
    assert not any(p.is_symlink() or p.suffix == ".jsonl" for p in output.rglob("*"))
    return output


def test_staging_is_repeatable_and_never_merges_with_existing_files(bundle, tmp_path):
    def contents(root):
        return {
            p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()
        }

    other = tmp_path / "second"
    asyncio.run(export_bundle(other))
    assert contents(other) == contents(bundle)
    (other / "private.jsonl").write_text("not for publication")
    with pytest.raises(FileExistsError):
        asyncio.run(export_bundle(other))
    assert (other / "private.jsonl").read_text() == "not for publication"


def test_each_hub_repo_carries_the_installed_gym_license(bundle):
    package = distribution("openclaw-gym")
    assert package.metadata["License-Expression"] == "MIT"
    notice = (Path(__file__).resolve().parents[1] / "LICENSE").read_text()
    assert package.read_text("licenses/LICENSE") == notice
    for root in bundle.iterdir():
        card = SpaceCard if root.name == "space" else DatasetCard
        assert card.load(root / "README.md").data.license == "mit"
        assert (root / "LICENSE").read_text() == notice


def test_bundle_supports_harbor_openenv_and_gym(bundle, tmp_path):
    root = bundle / "environment"
    assert {p.name for p in root.iterdir()} == {
        "LICENSE",
        "README.md",
        "tasks",
        "registry.json",
    }
    fruit, inbox = resolve_task_dirs(str(root), refresh=True)
    assert set(DatasetCard.load(root / "README.md").data.tags) == {
        "rl-environment",
        "harbor",
        "openenv",
    }
    (entry,) = Registry.from_path(root / "registry.json").datasets
    assert (entry.name, entry.version) == ("openclaw-gym", version("openclaw-gym"))
    assert [root / task.path for task in entry.tasks] == [fruit, inbox]
    assert all(t.git_url is None and t.git_commit_id is None for t in entry.tasks)
    configs = asyncio.run(DatasetConfig(path=root / "tasks").get_task_configs())
    assert {t.path for t in configs} == {fruit, inbox}
    for path, plan in [(fruit, Manifest.practice()), (inbox, sqlite.plan())]:
        plan.trial().task.verify(Task(path))
        loaded = load_practice(root, tmp_path / path.name, task_name=path.name)
        assert loaded.split == "train" and loaded.model == plan.model
        assert loaded.trial().task.digest == plan.trial().task.digest
        loaded.check_inputs(tmp_path / path.name / "tasks")
    assert (
        validate_space(bundle / "space")["task_digest"]
        == Manifest.practice().trial().task.digest
    )


def test_bundle_parquet_contains_only_synthetic_sqlite_training_steps(bundle, tmp_path):
    root = bundle / "transitions"
    assert {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()} == {
        "LICENSE",
        "README.md",
        "data/train.parquet",
    }
    assert "rl-environment" not in (
        DatasetCard.load(root / "README.md").data.tags or []
    )
    dataset = load_dataset(str(root), split="train", cache_dir=str(tmp_path))
    assert len(dataset) == 60
    assert set(dataset["seed"]) == set(sqlite.TRAINING_SEEDS)
    assert set(dataset["query_family"]) == set(sqlite.QUERIES)
    scores = asyncio.run(sqlite.train())
    observed = {}
    for start in range(0, len(dataset), 3):
        read, write, finish = [dataset[start + i] for i in range(3)]
        assert read["episode"] == write["episode"] == finish["episode"]
        assert [r["action"] for r in (read, write, finish)] == [
            "read",
            "write",
            "finish",
        ]
        assert (
            read["next_observation"]
            == write["observation"]
            == sqlite.QUERIES[write["query_family"]]
        )
        assert write["next_observation"] == finish["observation"] == "ok"
        assert read["reward"] == write["reward"] == 0
        assert not read["terminated"] and not write["terminated"]
        assert finish["terminated"] and finish["next_observation"] is None
        assert finish["matching_rows"] == 20
        assert finish["reward"] == max(
            0, 1 - finish["after_steps"] / finish["before_steps"]
        )
        key = (write["query_family"], write["content"].strip())
        observed.setdefault(key, []).append(finish["reward"])
    for query, choices in scores.items():
        for columns, expected in choices.items():
            values = observed[query, sqlite.INDEXES[columns]]
            assert len(values) == 2 and sum(values) / len(values) == expected


def test_remote_inbox_load_checks_selected_bytes_before_writing(
    bundle, tmp_path, monkeypatch
):
    import huggingface_hub

    root = bundle / "environment"
    pinned = "a" * 40

    def snapshot_download(**kwargs):
        assert kwargs["revision"] == pinned and kwargs["repo_type"] == "dataset"
        assert set(kwargs["allow_patterns"]) == {
            p.relative_to(root).as_posix()
            for p in (root / "tasks/inbox").rglob("*")
            if p.is_file()
        }
        return str(root)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot_download)
    loaded = load_practice(
        "example/gym", tmp_path / "ok", revision=pinned, task_name="inbox"
    )
    assert loaded.trial().task == sqlite.plan().trial().task
    with pytest.raises(ValueError):
        load_practice(root, tmp_path / "bad", task_name="../evaluation")
    assert not (tmp_path / "bad").exists()


def test_changed_inbox_verifier_never_creates_a_plan(bundle, tmp_path):
    import shutil

    root = shutil.copytree(bundle / "environment", tmp_path / "changed")
    (root / "tasks/inbox/environment/workload.py").write_text("raise RuntimeError()")
    with pytest.raises(ValueError, match="workload.py"):
        load_practice(root, tmp_path / "bad", task_name="inbox")
    assert not (tmp_path / "bad").exists()


def test_cli_selects_the_learned_policy_only_for_the_exact_inbox(
    bundle, tmp_path, monkeypatch
):
    from openclaw_gym import cli
    from openclaw_gym.runner import RunResult

    local = tmp_path / "local"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "openclaw-gym",
            "hf",
            "load",
            str(bundle / "environment"),
            "--task",
            "inbox",
            "--output",
            str(local),
        ],
    )
    cli.main()
    plan = Manifest.load(local / "practice.json")

    def run(prepared, report):
        (policy,) = prepared.policies
        frame = asyncio.run(sqlite.episode("mailbox").rollout(policy))
        assert frame.terminated and frame.reward and frame.reward > 0.9
        return RunResult(True, ())

    monkeypatch.setattr(cli, "_execute", run)
    opts = {"package": tmp_path / "unused.tgz", "tasks_dir": local / "tasks"}
    assert cli.run_command(plan, output=tmp_path / "good", **opts) == 0
    custom = plan.model_copy(
        update={"model": plan.model.model_copy(update={"thinking": "medium"})}
    )
    with pytest.raises(ValueError, match="supply a policy"):
        cli.run_command(custom, output=tmp_path / "bad", **opts)
    assert not (tmp_path / "bad").exists()

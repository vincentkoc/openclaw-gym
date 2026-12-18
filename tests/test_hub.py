"""HF Hub discovery, pinned downloads and training-only local loads."""

import asyncio
import json
import subprocess
import sys
import tomllib

import pytest
from harbor.models.job.config import DatasetConfig
from harbor.models.task.task import Task
from huggingface_hub import DatasetCard
from openenv.harbor.tasks import resolve_task_dirs

import openclaw_gym as gym
from openclaw_gym.hub import export_practice, export_space, load_practice

TASK = "tasks/fruit-count"
FILES = {
    "task.toml",
    "instruction.md",
    "environment/Dockerfile",
    "environment/fruit.txt",
    "tests/test.sh",
}


def test_hub_directory_works_with_both_native_loaders(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    root = tmp_path / "dataset"
    export_practice(root)
    card = DatasetCard.load(root / "README.md")
    assert card.data.license == "mit"
    assert set(card.data.tags) == {"rl-environment", "harbor", "openenv"}
    task_dir = root / TASK
    assert not any(p.is_symlink() for p in root.rglob("*"))
    assert {str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()} == {
        "LICENSE",
        "README.md",
        *(f"{TASK}/{name}" for name in FILES),
    }
    assert resolve_task_dirs(str(root), refresh=True) == [task_dir]
    dataset = DatasetConfig(path=root / "tasks")
    (config,) = asyncio.run(dataset.get_task_configs())
    assert config.path == task_dir
    gym.Manifest.practice().trial().task.verify(Task(task_dir))
    with pytest.raises(FileExistsError):
        export_practice(root)


def test_load_materializes_only_the_exact_training_task(tmp_path):
    dataset, output = tmp_path / "hf", tmp_path / "local"
    export_practice(dataset)
    (dataset / TASK / "unrelated.txt").write_text("ignore me")
    (dataset / "practice.json").write_text('{"split":"evaluation"}')
    (dataset / TASK / "tests/test.sh").chmod(0o600)
    plan = load_practice(dataset, output)
    assert plan == gym.Manifest.load(output / "practice.json")
    task = plan.trial().task
    assert plan.split == "train" and task.source == "local"
    assert task.digest == gym.Manifest.practice().trial().task.digest
    plan.check_inputs(output / "tasks")
    local = task.path(output / "tasks")
    assert not (local / "unrelated.txt").exists()
    assert (local / "tests/test.sh").stat().st_mode & 0o111
    assert not any(p.is_symlink() for p in local.rglob("*"))
    with pytest.raises(FileExistsError):
        load_practice(dataset, output)


@pytest.mark.parametrize("name", sorted(FILES))
def test_changed_task_never_creates_a_run_plan(tmp_path, name):
    dataset, output = tmp_path / "hf", tmp_path / "local"
    export_practice(dataset)
    (dataset / TASK / name).write_bytes(b"changed")
    with pytest.raises(ValueError, match="practice"):
        load_practice(dataset, output)
    assert not output.exists()


def test_hub_download_requires_a_commit_and_selects_only_task_files(
    tmp_path, monkeypatch
):
    import huggingface_hub

    dataset = tmp_path / "hf"
    export_practice(dataset)
    calls = []

    def snapshot_download(**kwargs):
        calls.append(kwargs)
        return str(dataset)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot_download)
    for rev in (None, "main", "0" * 39, "X" * 40):
        with pytest.raises(ValueError, match="revision"):
            load_practice("example/fruit", tmp_path / "bad", revision=rev)
    assert not calls
    plan = load_practice("example/fruit", tmp_path / "loaded", revision="a" * 40)
    assert plan.split == "train"
    (call,) = calls
    assert call["repo_id"] == "example/fruit"
    assert call.get("token") is None
    assert call["repo_type"] == "dataset" and call["revision"] == "a" * 40
    assert set(call["allow_patterns"]) == {f"{TASK}/{name}" for name in FILES}


def test_cli_hf_roundtrip_from_an_empty_directory(tmp_path, monkeypatch):
    def run(*args):
        proc = subprocess.run(
            [sys.executable, "-m", "openclaw_gym", *args],
            cwd=tmp_path,
            text=True,
            capture_output=True,
            timeout=30,
            check=True,
        )
        return json.loads(proc.stdout)

    exported = run("hf", "dataset", "--output", "hub")
    loaded = run("hf", "load", "hub", "--output", "local")
    report = run("validate", "local/practice.json", "--tasks-dir", "local/tasks")
    assert exported["task_digest"] == loaded["task_digest"]
    assert report["manifest"] == loaded["manifest"]
    assert report["order"] == ["practice-1"]

    # Exercise the real Hub SDK offline with the usual symlink-backed cache.
    revision = "a" * 40
    cache = tmp_path / "cache"
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("HF_HUB_CACHE", str(cache))
    snapshot = cache / "datasets--example--fruit/snapshots" / revision
    for name in FILES:
        file = snapshot / TASK / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.symlink_to(tmp_path / "hub" / TASK / name)
    downloaded = run(
        "hf", "load", "example/fruit", "--revision", revision, "--output", "cached"
    )
    assert downloaded == loaded
    assert not any(p.is_symlink() for p in (tmp_path / "cached").rglob("*"))
    assert (
        run("validate", "cached/practice.json", "--tasks-dir", "cached/tasks") == report
    )


def test_space_cli_stages_a_complete_native_package(tmp_path):
    from huggingface_hub import SpaceCard
    from openenv.cli._cli_utils import validate_env_structure
    from openenv.validation.manifest import NormalizedManifestV2
    from openenv.validation.parsers.openenv_yaml import OpenEnvYamlParser
    from openenv.validation.runtime.contracts import load_runtime_plan

    space = tmp_path / "space"
    result = subprocess.run(
        [sys.executable, "-m", "openclaw_gym", "hf", "space", "--output", "space"],
        cwd=tmp_path,
        capture_output=True,
        check=True,
        timeout=30,
    )
    task = gym.Manifest.practice().trial().task
    assert json.loads(result.stdout) == {"task_digest": task.digest}
    practice = Task(space / "openclaw_gym/practice")
    task.verify(practice)
    with pytest.raises(FileExistsError):
        export_space(space)

    assert not validate_env_structure(space)
    assert SpaceCard.load(space / "README.md").data.sdk == "docker"
    spec = OpenEnvYamlParser().parse(space)
    assert isinstance(spec, NormalizedManifestV2)
    assert spec.execution.kind == "openenv_ws"
    assert spec.resources.cpu == task.resources.cpus
    assert spec.resources.memory_mb == task.resources.memory_mb
    assert spec.resources.disk_mb == task.resources.storage_mb
    assert practice.config.agent.timeout_sec is not None
    assert spec.resources.episode_timeout_s == (
        practice.config.agent.timeout_sec + practice.config.verifier.timeout_sec
    )
    staged = gym.Manifest.load(space / "openclaw_gym/practice.json")
    assert staged.limits.episode_sec == spec.resources.episode_timeout_s
    assert staged.split == "train" and staged.trial().task == task
    assert (
        spec.task_distribution and spec.task_distribution.dataset_version == task.digest
    )
    fruit = (space / "openclaw_gym/practice/environment/fruit.txt").read_text()
    assert load_runtime_plan(space, spec.execution).actions == [
        {"operation": "read"},
        {"operation": "write", "count": fruit.splitlines().count("pear")},
        {"operation": "finish"},
    ]
    paths = {p.relative_to(space).as_posix() for p in space.rglob("*") if p.is_file()}
    assert {
        "Dockerfile",
        "LICENSE",
        "server/app.py",
        "client.py",
        "openclaw_gym/bridge.mjs",
    } <= paths
    assert not any(p.is_symlink() for p in space.rglob("*"))
    assert not any(
        "parity" in p or "native_task" in p or p.endswith(".jsonl") for p in paths
    )


def test_space_pins_the_python_environment_used_by_the_build(tmp_path):
    from packaging.requirements import Requirement
    from packaging.version import Version

    space = tmp_path / "space"
    export_space(space)
    project = tomllib.loads((space / "pyproject.toml").read_text())
    assert project["project"]["license"] == "MIT"
    versions = {}
    for line in (space / "requirements.txt").read_text().splitlines():
        name, version = line.split("==")
        assert name not in versions
        versions[name] = Version(version)
    for dependency in project["project"]["dependencies"]:
        required = Requirement(dependency)
        assert versions[required.name] in required.specifier
    dockerfile = (space / "Dockerfile").read_text()
    assert "--no-deps -r requirements.txt" in dockerfile
    assert "python -m pip check" in dockerfile


def test_space_validation_reports_the_real_sdk_verdict_without_building(tmp_path):
    from openenv.validation.runner import run_validation
    from openenv.validation.types import CheckStatus, Level

    space = tmp_path / "space"
    task = export_space(space)
    report = run_validation(space, max_level=Level.STATIC, skip_build=True)
    result = subprocess.run(
        [sys.executable, "-m", "openclaw_gym", "hf", "validate", "space"],
        cwd=tmp_path,
        capture_output=True,
        check=True,
        timeout=30,
    )
    assert json.loads(result.stdout) == {
        "source_digest": report.source_digest,
        "task_digest": task.digest,
        "sdk_verdict": report.verdict.value,
        "sdk_skipped": [
            r.check_id for r in report.results if r.status == CheckStatus.SKIP
        ],
        "image_checked": False,
    }


@pytest.mark.parametrize(
    ("name", "before", "after"),
    [
        ("openenv.yaml", "cpu: 2.0", "cpu: 1.0"),
        ("openenv.yaml", "episode_timeout_s: 150", "episode_timeout_s: 60"),
        ("openenv.yaml", "sha256:", "other:"),
        ("openclaw_gym/practice.json", '"train"', '"evaluation"'),
        ("openclaw_gym/practice/environment/fruit.txt", "pear", "apple"),
        ("validation/runtime.json", '"count": 3', '"count": 0'),
        ("pyproject.toml", "openenv==", "openenv>="),
        ("requirements.txt", "openenv==", "openenv>="),
        ("server/app.py", "import argparse", "raise RuntimeError('do not run')"),
    ],
)
def test_space_validation_rejects_source_changes(tmp_path, name, before, after):
    from openclaw_gym.hub import validate_space

    space = tmp_path / "space"
    export_space(space)
    path = space / name
    original = path.read_text()
    assert before in original
    path.write_text(original.replace(before, after))
    with pytest.raises(ValueError, match="OpenEnv validation failed|hf space"):
        validate_space(space)


def test_space_validation_surfaces_sdk_errors(tmp_path):
    from openclaw_gym.hub import validate_space

    with pytest.raises(ValueError, match="openenv.yaml"):
        validate_space(tmp_path)
    space = tmp_path / "space"
    export_space(space)
    (space / "openenv.yaml").write_text("validation: [")
    with pytest.raises(ValueError, match="static.manifest"):
        validate_space(space)

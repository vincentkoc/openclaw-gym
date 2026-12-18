"""Prepare a pinned public ShellBench task without executing its contents."""

import hashlib
import json
import re
from pathlib import Path

from harbor.models.task.config import TaskConfig
from harbor.models.task.task import Task
from harbor.publisher.packager import Packager

from openclaw_gym._records import create_private
from openclaw_gym.hub import _snapshot
from openclaw_gym.manifest import Manifest, Resources, TaskRef, TrialSpec

DATASET = "OpenClaw/ShellBench"
REVISION = "e823fefcd509c7767df7f63b4733b9fb3df1b5aa"
RELEASE_SHA256 = "510d7d66c7c4c33a80b6df045a756dc04f86797a2bf30f706629d58af0e69195"


def _files(root: Path, slug: str) -> dict[str, tuple[bytes, int]]:
    """Trust only the pinned public inventory. Hub cache files may be symlinks."""
    release = (root / "release.json").read_bytes()
    if hashlib.sha256(release).hexdigest() != RELEASE_SHA256:
        raise ValueError("expected the pinned public ShellBench release.json")
    inventory = json.loads(release)["files"]

    def checked(name: str) -> bytes:
        data = (root / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != inventory[name]["sha256"]:
            raise ValueError(f"ShellBench content mismatch in {name}")
        return data

    mode_data = checked("task-modes.json")
    modes = json.loads(mode_data)
    prefix = f"tasks/{slug}/"
    if prefix + "task.toml" not in inventory:
        raise ValueError("unknown public ShellBench task directory")
    files = {"release.json": (release, 0o600), "task-modes.json": (mode_data, 0o600)}
    for name in inventory:
        if name.startswith(prefix):
            executable = modes[name.removeprefix("tasks/")]
            files[name] = (checked(name), 0o755 if executable else 0o644)
    return files


def _allocation(config: TaskConfig, resources: Resources | None) -> Resources:
    env = config.environment
    if env.cpus is None and env.memory_mb is None and env.storage_mb is None:
        if resources is None:
            raise ValueError("this task needs --resources CPUS MEMORY_MIB STORAGE_MIB")
        return resources
    declared = Resources.declared(env)
    if resources is not None and resources != declared:
        raise ValueError("allocation conflicts with ShellBench task resources")
    return declared


def _reference(task: Task, resources: Resources) -> TaskRef:
    # Many legacy tasks have no Harbor namespace. The public directory is stable.
    digest, _ = Packager.compute_content_hash(task.task_dir)
    return TaskRef(
        source="shellbench",
        name=f"shellbench/{task.task_dir.name}",
        digest=f"sha256:{digest}",
        resources=resources,
        reward_key="reward",
    )


def verify_task(task: Task, ref: TaskRef) -> None:
    """Recheck the public pin and permissions. Harbor's digest covers bytes only."""
    path = task.task_dir
    root = path.parent.parent
    files = _files(root, path.name)
    actual = set()
    for entry in path.rglob("*"):
        if entry.is_symlink():
            raise ValueError("unexpected link in staged ShellBench task")
        name = entry.relative_to(root).as_posix()
        mode = entry.stat().st_mode & 0o7777
        if entry.is_dir() and mode == 0o755:
            continue
        if name not in files or not entry.is_file() or mode != files[name][1]:
            raise ValueError(f"unexpected ShellBench file or mode in {name}")
        actual.add(name)
    if actual != set(files) - {"release.json", "task-modes.json"}:
        raise ValueError("incomplete ShellBench task")
    if ref != _reference(task, _allocation(task.config, ref.resources)):
        raise ValueError("ShellBench trial does not match the public task")


def prepare(
    slug: str,
    output: Path,
    *,
    snapshot: Path | None = None,
    resources: Resources | None = None,
    plan: Manifest | None = None,
) -> dict[str, object]:
    """Stage exactly one evaluation task. Only a caller-supplied plan can set a model."""
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", slug):
        raise ValueError("expected a public ShellBench task directory name")
    if plan is not None and (plan.split != "evaluation" or plan.evaluation):
        raise ValueError("ShellBench requires a general evaluation plan")
    if output.exists():
        raise FileExistsError(output)
    relative = f"tasks/{slug}"
    if snapshot is None:
        snapshot = _snapshot(
            DATASET,
            REVISION,
            ["release.json", "task-modes.json", f"{relative}/*"],
            anonymous=True,
        )
    files = _files(snapshot, slug)
    config = TaskConfig.model_validate_toml(files[f"{relative}/task.toml"][0].decode())
    allocation = _allocation(config, resources)
    output.mkdir(mode=0o700, parents=True)
    for name, (data, mode) in files.items():
        path = output / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as file:
            file.write(data)
        path.chmod(mode)
    # The private parent protects the run. Harbor must be able to copy
    # traversable directories to a non-root verifier even under umask 077.
    for directory in (output / "tasks").rglob("*"):
        if directory.is_dir():
            directory.chmod(0o755)

    ref = _reference(Task(output / relative), allocation)
    trial = TrialSpec(id=slug, task=ref)
    with create_private(output / "trial.json") as file:
        file.write(trial.model_dump_json(indent=2) + "\n")
    if plan is not None:
        plan.with_trials(trial).save(output / "evaluation.json", indent=2)
    return {
        "dataset": DATASET,
        "revision": REVISION,
        "split": "evaluation",
        "task": slug,
        "task_digest": ref.digest,
        "task_files": len(files) - 2,
        "resources": allocation.model_dump(),
        "judge_variables": sorted(
            k for k in config.verifier.env if k.startswith("AGENT_JUDGE_")
        ),
    }

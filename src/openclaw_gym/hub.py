"""Build a Hugging Face RL environment or load its pinned practice task."""

import asyncio
import json
import re
from importlib.metadata import distribution, version
from pathlib import Path
from tempfile import TemporaryDirectory

from openclaw_gym.manifest import PRACTICE, Manifest, TaskRef, TrialSpec
from openclaw_gym.space_assets import write_assets

# Harbor discovers one task.toml per direct child of tasks/. Never ship a
# checkout, a run directory, or extra files from the local package or the Hub.
_TASK = Path("tasks/fruit-count")
_COMMON = (
    "task.toml",
    "instruction.md",
    "environment/Dockerfile",
    "tests/test.sh",
)
_FILES = (*_COMMON, "environment/fruit.txt")
_INBOX_FILES = (*_COMMON, "environment/query.sql", "environment/workload.py")


def _read_files(root: Path, names: tuple[str, ...]) -> dict[str, bytes]:
    return {name: (root / name).read_bytes() for name in names}


def _practice_files(name: str) -> tuple[Manifest, dict[str, bytes]]:
    if name == "fruit-count":
        return Manifest.practice(), _read_files(PRACTICE, _FILES)
    if name == "inbox":
        from openclaw_gym.examples import sqlite

        return sqlite.plan(), _read_files(sqlite.TASK, _INBOX_FILES)
    raise ValueError("expected a fruit-count or inbox practice task")


def _write_task(path: Path, files: dict[str, bytes]) -> None:
    for name, content in files.items():
        target = path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as file:
            file.write(content)
    # Hub snapshots do not preserve the executable bit.
    (path / "tests/test.sh").chmod(0o755)


def write_license(output: Path) -> None:
    """Keep the installed distribution's notice with each standalone Hub repo."""
    notice = distribution("openclaw-gym").read_text("licenses/LICENSE")
    if not notice:
        raise ValueError("missing MIT license in the installed openclaw-gym package")
    (output / "LICENSE").write_text(notice)


def _stage(output: Path, task: Path, plan: Manifest) -> TaskRef:
    plan.check_inputs()
    output.mkdir(mode=0o700, parents=True)
    write_license(output)
    _write_task(output / task, _read_files(PRACTICE, _FILES))
    return plan.trial().task


def export_practice(output: Path) -> TaskRef:
    """Stage a new, self-contained Harbor dataset for the Hub. No upload."""
    task = _stage(output, _TASK, Manifest.practice())
    card = Path(__file__).with_name("hf_dataset.md")
    (output / "README.md").write_bytes(card.read_bytes())
    return task


def export_space(output: Path) -> TaskRef:
    """Stage a native OpenEnv Docker Space and client. No build or upload."""
    from openclaw_gym.space_assets.server.driver import space_plan

    plan = space_plan()
    task = _stage(output, Path("openclaw_gym/practice"), plan)
    write_assets(output, plan)
    return task


def validate_space(root: Path) -> dict[str, object]:
    """Check a fresh practice Space offline, without importing its server."""
    try:
        from openenv.validation.runner import run_validation, source_digest
        from openenv.validation.signature import SignatureError, UnsupportedPackageError
        from openenv.validation.types import CheckStatus, Level, Verdict
    except ModuleNotFoundError as exc:
        if exc.name != "openenv":
            raise
        raise ValueError("install openclaw-gym[openenv] to validate a Space") from None

    if not (root / "openenv.yaml").is_file():
        raise ValueError("expected a practice Space directory containing openenv.yaml")
    try:
        report = run_validation(root, max_level=Level.STATIC, skip_build=True)
    except (SignatureError, UnsupportedPackageError) as exc:
        raise ValueError(str(exc)) from exc

    failed = [
        r.check_id
        for r in report.results
        if r.status in (CheckStatus.ERROR, CheckStatus.FAIL)
    ]
    if failed:
        raise ValueError(f"OpenEnv validation failed on {', '.join(failed)}")
    if report.verdict == Verdict.FAIL or report.manifest is None:
        raise ValueError("OpenEnv did not accept the Space manifest")

    # Use OpenEnv's own source boundary even when its graders skip checks.
    with TemporaryDirectory() as directory:
        reference = Path(directory) / "space"
        task = export_space(reference)
        if report.source_digest != source_digest(reference):
            raise ValueError(
                "Space source differs from this Gym installation. "
                "Regenerate with 'openclaw-gym hf space --output NEW_DIRECTORY'."
            )
    return {
        "source_digest": report.source_digest,
        "task_digest": task.digest,
        "sdk_verdict": report.verdict.value,
        "sdk_skipped": [
            r.check_id for r in report.results if r.status == CheckStatus.SKIP
        ],
        "image_checked": False,
    }


def _snapshot(
    repo_id: str, revision: str | None, paths: list[str], *, anonymous: bool = False
) -> Path:
    if not revision or not re.fullmatch("[0-9a-f]{40}", revision):
        raise ValueError("pin a Hub dataset revision to a full commit SHA")
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        raise ValueError(
            "install openclaw-gym[huggingface] for Hub downloads"
        ) from None

    return Path(
        snapshot_download(
            repo_id=repo_id,
            repo_type="dataset",
            revision=revision,
            allow_patterns=paths,
            token=False if anonymous else None,
        )
    )


def load_practice(
    source: Path | str,
    output: Path,
    *,
    revision: str | None = None,
    task_name: str = "fruit-count",
) -> Manifest:
    """Use a local dataset Path or a Hub repo ID at an immutable revision.

    Only the bundled practice tasks may cross this boundary. The installed
    package supplies all model, budget and split fields.
    """
    plan, files = _practice_files(task_name)
    task_path = Path("tasks") / task_name
    if isinstance(source, Path):
        if revision is not None:
            raise ValueError("revision applies only to a Hub repo ID")
        root = source
    else:
        root = _snapshot(source, revision, [f"{task_path}/{name}" for name in files])

    spec = plan.trial()
    # Materialize ordinary files for Harbor's tar upload, even when the Hub
    # cache uses symlinks. Check bytes before parsing any downloaded config.
    for name, expected in files.items():
        if (root / task_path / name).read_bytes() != expected:
            raise ValueError(f"unexpected practice task contents in {name}")

    output.mkdir(mode=0o700, parents=True)
    destination = output / "tasks" / spec.task.name
    _write_task(destination, files)
    task = TaskRef.from_local(destination, reward_key=spec.task.reward_key)
    if task.digest != spec.task.digest or task.name != spec.task.name:
        raise ValueError("practice task identity mismatch")
    loaded = plan.with_trials(TrialSpec(id=spec.id, task=task))
    loaded.save(output / "practice.json", indent=2)
    return loaded


async def export_bundle(output: Path) -> dict[str, int]:
    """Stage three Hub repositories from installed examples. Never read run logs."""
    try:
        from openclaw_gym.huggingface import save_inbox_samples
    except ModuleNotFoundError as exc:
        if exc.name != "datasets":
            raise
        raise ValueError(
            "install openclaw-gym[huggingface] to stage a bundle"
        ) from None

    tasks = await asyncio.to_thread(_stage_environments, output)
    episodes, rows = await save_inbox_samples(output / "transitions")
    return {"tasks": tasks, "episodes": episodes, "transitions": rows}


def _stage_environments(output: Path) -> int:
    from harbor.models.registry import DatasetSpec, RegistryTaskId
    from harbor.models.task.task import Task

    output.mkdir(mode=0o700, parents=True)
    environment = output / "environment"
    tasks = []
    for name in ("fruit-count", "inbox"):
        plan, files = _practice_files(name)
        path = Path("tasks") / name
        _write_task(environment / path, files)
        plan.trial().task.verify(Task(environment / path))
        tasks.append(RegistryTaskId(name=name, path=path))
    dataset = DatasetSpec(
        name="openclaw-gym",
        version=version("openclaw-gym"),
        description="OpenClaw file and SQLite training tasks",
        tasks=tasks,
    )
    (environment / "registry.json").write_text(
        json.dumps([dataset.model_dump(mode="json", exclude_none=True)], indent=2)
        + "\n"
    )
    write_license(environment)
    (environment / "README.md").write_text(f"""---
pretty_name: OpenClaw Gym training tasks
license: mit
tags: [rl-environment, harbor, openenv]
---

# OpenClaw Gym training tasks

Count pears in a file or speed up an inbox query. Both tasks run locally with
Harbor. Fruit count scores the exact answer. Inbox scores the fraction of
SQLite steps saved while preserving all 20 results.

Use `openclaw-gym@{dataset.version}` with Harbor's `--dataset` and the dataset
Git URL with `--repo`. OpenEnv can discover both task directories with
`openenv.harbor.tasks.resolve_task_dirs`. Supply your own solver.

From a local snapshot, use OpenClaw Gym to load either `inbox` or `fruit-count`.

```sh
openclaw-gym hf load . --task inbox --output ../inbox
openclaw-gym validate ../inbox/practice.json --tasks-dir ../inbox/tasks
harbor datasets list --registry-path registry.json
```
""")
    export_space(output / "space")
    return len(tasks)

"""Build a Hugging Face RL environment or load its pinned practice task."""

import re
from pathlib import Path

from openclaw_gym.manifest import PRACTICE, Manifest, TaskRef, TrialSpec
from openclaw_gym.space_assets import write_assets

# Harbor discovers one task.toml per direct child of tasks/. Never ship a
# checkout, a run directory, or extra files from the local package or the Hub.
_TASK = Path("tasks/fruit-count")
_FILES = (
    "task.toml",
    "instruction.md",
    "environment/Dockerfile",
    "environment/fruit.txt",
    "tests/test.sh",
)


def _write_task(path: Path, files: dict[str, bytes]) -> None:
    for name, content in files.items():
        target = path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as file:
            file.write(content)
    # Hub snapshots do not preserve the executable bit.
    (path / "tests/test.sh").chmod(0o755)


def _stage(output: Path, task: Path, plan: Manifest) -> TaskRef:
    plan.check_inputs()
    output.mkdir(mode=0o700, parents=True)
    _write_task(output / task, {f: (PRACTICE / f).read_bytes() for f in _FILES})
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


def _snapshot(repo_id: str, revision: str | None) -> Path:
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
            allow_patterns=[f"{_TASK}/{name}" for name in _FILES],
        )
    )


def load_practice(
    source: Path | str, output: Path, *, revision: str | None = None
) -> Manifest:
    """Use a local dataset Path or a Hub repo ID at an immutable revision.

    Only the bundled practice task may cross this boundary. The installed
    package supplies all model, budget and split fields.
    """
    if isinstance(source, Path):
        if revision is not None:
            raise ValueError("revision applies only to a Hub repo ID")
        root = source
    else:
        root = _snapshot(source, revision)

    plan = Manifest.practice()
    spec = plan.trial()
    # Materialize ordinary files for Harbor's tar upload, even when the Hub
    # cache uses symlinks. Check bytes before parsing any downloaded config.
    files = {}
    for name in _FILES:
        content = (root / _TASK / name).read_bytes()
        if content != (PRACTICE / name).read_bytes():
            raise ValueError(f"unexpected practice task contents in {name}")
        files[name] = content

    output.mkdir(mode=0o700, parents=True)
    destination = output / "tasks" / spec.task.name
    _write_task(destination, files)
    task = TaskRef.from_local(destination, reward_key=spec.task.reward_key)
    if task.digest != spec.task.digest or task.name != spec.task.name:
        raise ValueError("practice task identity mismatch")
    loaded = plan.with_trials(TrialSpec(id=spec.id, task=task))
    loaded.save(output / "practice.json", indent=2)
    return loaded

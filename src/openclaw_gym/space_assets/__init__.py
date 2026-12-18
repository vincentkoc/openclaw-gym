"""Stage just the files required to build a standalone OpenEnv Docker Space."""

from pathlib import Path

from openclaw_gym.manifest import Manifest

# Include the training bridge and its import closure. Keep the CLI, benchmark
# fixtures, private run data and the rest of the checkout out of the image.
_RUNTIME = (
    "__init__.py",
    "_native.py",
    "_records.py",
    "accounting.py",
    "agent.py",
    "bridge.mjs",
    "episode.py",
    "gateway.py",
    "harbor.py",
    "manifest.py",
    "openenv.py",
    "policy.py",
    "runner.py",
    "runtime.py",
    "streaming.py",
    "timing.py",
    "trace.py",
    "training.py",
)
_ASSETS = (
    "Dockerfile",
    "README.md",
    "client.py",
    "project.toml",
    "requirements.txt",
    "server/__init__.py",
    "server/app.py",
    "server/driver.py",
    "validation/runtime.json",
)


def write_assets(output: Path, plan: Manifest) -> None:
    assets = Path(__file__).parent
    plan.save(output / "openclaw_gym/practice.json", indent=2)
    (output / "openenv.yaml").write_text(
        (assets / "openenv.yaml.in")
        .read_text()
        .format(task=plan.trial().task, limits=plan.limits)
    )
    (output / "__init__.py").write_text("from .client import play as play\n")
    outputs = output / "outputs"
    outputs.mkdir()
    (outputs / ".gitignore").write_text("*\n!.gitignore\n")
    for name in _ASSETS:
        dest = output / ("pyproject.toml" if name == "project.toml" else name)
        dest.parent.mkdir(exist_ok=True)
        dest.write_bytes((assets / name).read_bytes())
    for name in _RUNTIME:
        (output / "openclaw_gym" / name).write_bytes(
            (assets.parent / name).read_bytes()
        )

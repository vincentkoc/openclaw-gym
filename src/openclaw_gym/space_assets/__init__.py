"""Stage just the files required to build a standalone OpenEnv Docker Space."""

from pathlib import Path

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
    "practice.json",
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
    "openenv.yaml",
    "project.toml",
    "server/__init__.py",
    "server/app.py",
    "server/driver.py",
    "validation/runtime.json",
)


def write_assets(output: Path) -> None:
    assets = Path(__file__).parent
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

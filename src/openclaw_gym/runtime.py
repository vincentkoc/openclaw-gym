"""Observe Harbor's Docker environments without managing containers ourselves."""

import asyncio
import os
import re
import stat
from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path

from harbor.environments.docker.docker import DockerEnvironment
from harbor.models.task.artifacts import with_convention_entry
from harbor.trial.artifact_handler import artifact_host_path
from harbor.trial.trial import Trial

from openclaw_gym.manifest import Manifest, Resources


@dataclass
class Runtime:
    project: str
    resources: Resources
    image_id: str | None = None
    containers_removed: bool | None = None
    stopped: asyncio.Event = field(default_factory=asyncio.Event, repr=False)


# Harbor constructs a separate verifier environment internally. Both phases
# inherit the trial's task-local sink, including shielded shutdown tasks.
@dataclass
class _Scope:
    records: list[Runtime]
    sources: dict[str, Path] = field(default_factory=dict)


_scope: ContextVar[_Scope] = ContextVar("harbor_trial")


@contextmanager
def observe(trial: Trial, plan: Manifest, records: list[Runtime]) -> Generator[None]:
    scope = _Scope(records)
    if plan.artifact_transfer:
        entries = with_convention_entry(
            [*trial.task.config.artifacts, *trial.config.artifacts],
            convention_source=trial.agent_env_paths.artifacts_dir.as_posix(),
        )
        scope.sources = {
            entry.source: artifact_host_path(trial.paths.artifacts_dir, entry)
            for entry in entries
        }
    token = _scope.set(scope)
    try:
        yield
    finally:
        _scope.reset(token)


def _directory_modes(source: Path, staged: Path) -> list[tuple[Path, int]]:
    # Walk only the directories retained by Harbor's tar data filter. Neither
    # side may substitute a symlink for a directory in the matching tree.
    if staged.resolve() != staged or source.resolve() != source:
        raise ValueError("expected real artifact directories")
    modes = []
    for current, children, _ in os.walk(staged, followlinks=False):
        directory = Path(current)
        original = source / directory.relative_to(staged)
        mode = original.lstat().st_mode
        if not stat.S_ISDIR(mode):
            children.clear()
            continue
        modes.append((directory, mode & 0o755))
    return modes


class ObservedDocker(DockerEnvironment):
    record: Runtime | None = None

    async def _observe(self, *args: str) -> str:
        process = await asyncio.create_subprocess_exec(
            *self._engine_cmd(*args),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
        result = await self._collect_buffered_output(
            process, timeout_sec=15, stdin_data=None
        )
        if result.return_code:
            raise RuntimeError("Docker runtime inspection failed")
        return (result.stdout or "").strip()

    async def start(self, force_build: bool) -> None:
        self.record = Runtime(self.session_id, Resources.declared(self.task_env_config))
        _scope.get().records.append(self.record)
        await super().start(force_build)
        running = await self._run_docker_compose_command(
            ["ps", "-q", "main"], timeout_sec=15
        )
        ids = [
            line
            for line in (running.stdout or "").splitlines()
            if re.fullmatch(r"[0-9a-f]{12,64}", line)
        ]
        if len(ids) != 1:
            raise RuntimeError("expected one Harbor main container")
        image = await self._observe(
            "container", "inspect", "--format", "{{.Image}}", ids[0]
        )
        if not re.fullmatch(r"sha256:[0-9a-f]{64}", image):
            raise RuntimeError("missing runtime image ID")
        self.record.image_id = image

    async def upload_dir(self, source_dir: Path | str, target_dir: str) -> None:
        original = _scope.get().sources.get(target_dir)
        staged = Path(source_dir)
        # Only touch the disposable copy in this trial, never the grader,
        # agent files, or another trial's source artifacts.
        if (
            original is None
            or staged.parent.parent.parent != self.trial_paths.trial_dir
            or not staged.parent.parent.name.startswith(".verifier-artifacts-")
            or staged.name != original.name
        ):
            await super().upload_dir(source_dir, target_dir)
            return
        modes = await asyncio.to_thread(_directory_modes, original, staged)
        try:
            for directory, mode in reversed(modes):
                directory.chmod(mode, follow_symlinks=False)
            await super().upload_dir(source_dir, target_dir)
        finally:
            # Restore owner access top-down for Harbor's rmtree, including
            # read-only directories and interrupted transfers.
            for directory, _ in modes:
                directory.chmod(0o700, follow_symlinks=False)

    async def stop(self, delete: bool) -> None:
        try:
            await super().stop(delete)
            if self.record is not None and delete:
                # Harbor 0.27 logs compose-down failures without raising.
                remaining = await self._observe(
                    "ps",
                    "-aq",
                    "--filter",
                    f"label=com.docker.compose.project={self.session_id}",
                )
                self.record.containers_removed = not remaining
                if remaining:
                    raise RuntimeError("Harbor project still has containers")
        finally:
            if self.record is not None:
                self.record.stopped.set()

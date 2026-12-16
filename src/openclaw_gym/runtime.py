"""Observe Harbor's Docker environments without managing containers ourselves."""

import asyncio
import os
import re
import stat
from collections.abc import Callable, Generator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from time import monotonic_ns

from harbor.environments.base import BaseEnvironment, ExecResult, OutputCallback
from harbor.environments.docker.docker import DockerEnvironment
from harbor.models.task.artifacts import with_convention_entry
from harbor.models.task.task import Task
from harbor.models.task.verifier_mode import resolve_effective_verifier_env_config
from harbor.trial.artifact_handler import artifact_host_path
from harbor.trial.trial import Trial

from openclaw_gym import streaming
from openclaw_gym.manifest import Manifest, Resources


@dataclass
class Runtime:
    project: str
    resources: Resources
    container_id: str | None = None
    image_id: str | None = None
    containers_removed: bool | None = None
    project_removed: bool | None = None
    stopped: asyncio.Event = field(default_factory=asyncio.Event, repr=False)


# Harbor constructs a separate verifier environment internally. Both phases
# inherit the trial's task-local sink, including shielded shutdown tasks.
@dataclass
class _Scope:
    records: list[Runtime]
    terminal_bench: bool
    agent: BaseEnvironment
    agent_resources: Resources | None = None
    verifier_resources: Resources | None = None
    verifier_project: str | None = None
    sources: dict[str, Path] = field(default_factory=dict)


_scope: ContextVar[_Scope] = ContextVar("harbor_trial")


@dataclass(frozen=True)
class ComposeAck:
    project: str
    container_id: str
    compose_pid: int
    turn: int
    part: int
    final: bool
    sha256: str
    observed_ns: int


# Fixture only. The observer receives no payload, pipe or control future.
compose_observer: ContextVar[Callable[[ComposeAck], None] | None] = ContextVar(
    "compose_observer", default=None
)


def _ack_sink(process: asyncio.subprocess.Process) -> streaming.ObserveAck | None:
    observer = compose_observer.get()
    if observer is None:
        return None
    scope = _scope.get()
    if not scope.terminal_bench or not isinstance(process, asyncio.subprocess.Process):
        raise RuntimeError("expected a native evaluation exec")
    (agent,) = scope.records
    container = agent.container_id
    if not container or agent.stopped.is_set():
        raise RuntimeError("missing running agent for Compose observation")

    def observed(turn: int, part: int, final: bool, digest: str) -> None:
        observer(
            ComposeAck(
                agent.project,
                container,
                process.pid,
                turn,
                part,
                final,
                digest,
                monotonic_ns(),
            )
        )

    return observed


@contextmanager
def observe(trial: Trial, plan: Manifest, records: list[Runtime]) -> Generator[None]:
    scope = _Scope(
        records,
        terminal_bench=plan.evaluation is not None,
        agent=trial.agent_environment,
    )
    if plan.evaluation:
        # Harbor mutates runtime configs when applying overrides. Retain expected
        # phase resources from the task bytes, not those mutable runtime objects.
        declared = Task(trial.task.task_dir)
        scope.agent_resources = plan.evaluation.resources(
            Resources.declared(declared.config.environment)
        )
        verifier = resolve_effective_verifier_env_config(declared.config, None)
        if verifier is not None:
            scope.verifier_resources = plan.evaluation.resources(
                Resources.declared(verifier)
            )
            # Single-instruction trials use Harbor's "trial" verifier key.
            scope.verifier_project = trial._separate_verifier_session_id("trial")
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

    async def _run_docker_compose_command(
        self,
        command: list[str],
        check: bool = True,
        timeout_sec: int | None = None,
        stdin_data: bytes | None = None,
        on_output: OutputCallback | None = None,
    ) -> ExecResult:
        if streaming.bridge.get() is not None:
            if command[0] != "exec" or stdin_data is not None:
                raise RuntimeError("expected a dedicated bridge exec")
            # Harbor 0.27 opens stdin only for a non-None payload. Use its
            # collector hook below to drive both pipes, without a TTY or logs.
            command = ["exec", "-T", *command[1:]]
            stdin_data, on_output = b"", None
        return await super()._run_docker_compose_command(
            command,
            check=check,
            timeout_sec=timeout_sec,
            stdin_data=stdin_data,
            on_output=on_output,
        )

    @staticmethod
    async def _collect_buffered_output(
        process: asyncio.subprocess.Process,
        *,
        timeout_sec: int | None,
        stdin_data: bytes | None = None,
    ) -> ExecResult:
        respond = streaming.bridge.get()
        if respond is not None:
            try:
                if process.stdout is None or process.stdin is None:
                    raise RuntimeError("missing bridge pipes")
                with streaming.replies(None):
                    async with asyncio.timeout(timeout_sec):
                        await streaming.exchange(
                            process.stdout,
                            process.stdin,
                            respond,
                            on_ack=_ack_sink(process),
                        )
                        return ExecResult(return_code=await process.wait())
            except BaseException:
                await DockerEnvironment._terminate_process(process)
                raise
        # Harbor 0.27 reaps streamed commands on cancellation, but its buffered
        # path can otherwise leave compose up running past project teardown.
        try:
            return await DockerEnvironment._collect_buffered_output(
                process, timeout_sec=timeout_sec, stdin_data=stdin_data
            )
        except asyncio.CancelledError:
            await DockerEnvironment._terminate_process(process)
            raise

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
        scope = _scope.get()
        resources = Resources.declared(self.task_env_config)
        if (
            scope.terminal_bench
            and self is not scope.agent
            and self.session_id != scope.verifier_project
        ):
            raise RuntimeError("unexpected Terminal-Bench environment")
        expected = (
            scope.agent_resources if self is scope.agent else scope.verifier_resources
        )
        if scope.terminal_bench and resources != expected:
            raise RuntimeError(
                "Harbor environment differs from the Terminal-Bench limits"
            )
        self.record = Runtime(self.session_id, resources)
        scope.records.append(self.record)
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
        identity = await self._observe(
            "container",
            "inspect",
            "--format",
            "{{.Id}} {{.Image}} {{.State.Running}} "
            '{{index .Config.Labels "com.docker.compose.project"}} '
            '{{index .Config.Labels "com.docker.compose.service"}}',
            ids[0],
        )
        fields = identity.split()
        if (
            fields[2:] != ["true", self.session_id, "main"]
            or not re.fullmatch(r"[0-9a-f]{64}", fields[0])
            or not fields[0].startswith(ids[0])
            or not re.fullmatch(r"sha256:[0-9a-f]{64}", fields[1])
        ):
            raise RuntimeError(
                "expected a running main container in this Harbor project"
            )
        if compose_observer.get() is not None:
            if type(self) is not ObservedDocker or self.runtime().compose != (
                "docker",
                "compose",
            ):
                raise RuntimeError("native fixture requires Docker Compose")
            limits = await self._observe(
                "container",
                "inspect",
                "--format",
                "{{.HostConfig.NanoCpus}} {{.HostConfig.Memory}}",
                fields[0],
            )
            if (
                limits
                != f"{int(resources.cpus * 10**9)} {resources.memory_mb * 1024**2}"
            ):
                raise RuntimeError(
                    "Docker CPU or memory limit differs from the fixture"
                )
        self.record.container_id, self.record.image_id = fields[:2]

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

    async def _verify_cleanup(self, record: Runtime) -> None:
        # Harbor may log a compose-down failure without raising. Never infer
        # ownership from a container name or clean an unrelated resource.
        label = f"label=com.docker.compose.project={record.project}"
        record.containers_removed = not await self._observe(
            "container", "ls", "-aq", "--filter", label
        )
        networks = await self._observe("network", "ls", "-q", "--filter", label)
        volumes = await self._observe("volume", "ls", "-q", "--filter", label)
        record.project_removed = (
            record.containers_removed and not networks and not volumes
        )
        if not record.project_removed:
            raise RuntimeError("resources remain in this Harbor project")

    async def stop(self, delete: bool) -> None:
        try:
            await super().stop(delete)
        finally:
            if self.record is not None:
                try:
                    if delete:
                        await self._verify_cleanup(self.record)
                finally:
                    self.record.stopped.set()

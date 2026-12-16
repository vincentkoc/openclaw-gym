"""Observe Harbor's Docker environments without managing containers ourselves."""

import asyncio
import re
from contextvars import ContextVar
from dataclasses import dataclass, field

from harbor.environments.docker.docker import DockerEnvironment

from openclaw_gym.manifest import Resources


@dataclass
class Runtime:
    project: str
    resources: Resources
    image_id: str | None = None
    containers_removed: bool | None = None
    stopped: asyncio.Event = field(default_factory=asyncio.Event, repr=False)


# Harbor constructs a separate verifier environment internally. Both phases
# inherit the trial's task-local sink, including shielded shutdown tasks.
runtimes: ContextVar[list[Runtime]] = ContextVar("runtimes")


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
        runtimes.get().append(self.record)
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

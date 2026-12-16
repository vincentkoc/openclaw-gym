"""Run the training bridge inside an isolated worker with a fixed workspace."""

import asyncio
import json
import os
import signal
from contextlib import suppress
from pathlib import Path

from openclaw_gym.episode import Decide, Payload
from openclaw_gym.manifest import Manifest
from openclaw_gym.policy import BRIDGE, as_stream, launch


async def stop_child(child: asyncio.subprocess.Process) -> None:
    """Each worker subprocess leads its own process group, including the CLI."""
    if child.returncode is not None:
        return
    with suppress(ProcessLookupError):
        os.killpg(child.pid, signal.SIGTERM)
    try:
        async with asyncio.timeout(5):
            await child.wait()
    except TimeoutError:
        with suppress(ProcessLookupError):
            os.killpg(child.pid, signal.SIGKILL)
        await child.wait()


async def run_native(
    plan: Manifest,
    decide: Decide,
    *,
    package_root: Path,
    workspace: Path,
    root: Path,
    instruction: str,
) -> Payload:
    """Exchange private messages with one real OpenClaw child. No Docker socket."""
    if plan.split != "train":
        raise ValueError("expected a training plan")
    config = {"tools": {"allow": ["read", "write"], "fs": {"workspaceOnly": True}}}
    job = root / "job.json"
    job.touch(mode=0o600, exist_ok=False)
    job.write_text(json.dumps(launch(plan, instruction, config)))
    child = await asyncio.create_subprocess_exec(
        "node",
        BRIDGE,
        root,
        package_root,
        cwd=workspace,
        env={"PATH": os.environ["PATH"], "HOME": str(root)},
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
        start_new_session=True,
    )
    number = 0
    try:
        assert child.stdout is not None
        async with asyncio.timeout(plan.limits.agent_sec):
            async for line in child.stdout:
                number += 1
                if line != f"gym-request {number}\n".encode():
                    raise RuntimeError("unexpected OpenClaw bridge message")
                request = json.loads((root / f"request-{number}.json").read_bytes())
                action = await decide(request)
                temp = root / "reply.tmp"
                temp.touch(mode=0o600, exist_ok=False)
                temp.write_bytes(as_stream(action))
                temp.rename(root / f"reply-{number}.sse")
            if await child.wait() != 0:
                raise RuntimeError("OpenClaw bridge failed")
    finally:
        await stop_child(child)
    runtime = json.loads((root / "runtime.json").read_bytes())
    if not (
        number
        and runtime.get("agentOk") is True
        and runtime.get("exported") is True
        and runtime.get("requests") == number
    ):
        raise RuntimeError("incomplete OpenClaw session")
    return runtime

"""One container, one private OpenClaw session, one unchanged practice grader."""

import asyncio
import os
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from harbor.models.task.task import Task

from openclaw_gym._native import run_native, stop_child
from openclaw_gym.episode import Decide, Outcome
from openclaw_gym.manifest import PRACTICE, Manifest
from openclaw_gym.policy import EVENTS
from openclaw_gym.timing import read_events

ACTIVE = Path("/tmp/openclaw-practice")
WORKSPACE = Path("/app")
PACKAGE = Path("/opt/native/node_modules/openclaw")
REWARD = Path("/logs/verifier/reward.txt")
INSTRUCTION = (PRACTICE / "instruction.md").read_text()
VERIFIER_SECONDS = int(Task(PRACTICE).config.verifier.timeout_sec)


def space_plan() -> Manifest:
    """Bound a single already-built Space episode to agent and verifier time."""
    plan = Manifest.practice()
    limits = plan.limits.model_copy(
        update={"episode_sec": plan.limits.agent_sec + VERIFIER_SECONDS}
    )
    return plan.model_copy(update={"limits": limits})


async def grade() -> Outcome:
    verifier = await asyncio.create_subprocess_exec(
        "/bin/sh",
        PRACTICE / "tests/test.sh",
        cwd=WORKSPACE,
        env={"PATH": os.environ["PATH"]},
        start_new_session=True,
    )
    try:
        async with asyncio.timeout(VERIFIER_SECONDS):
            status = await verifier.wait()
    finally:
        await stop_child(verifier)
    return _result(status)


def _result(status: int) -> Outcome:
    if status == 0 and REWARD.is_file():
        reward = REWARD.read_bytes()
        if reward in (b"0\n", b"1\n"):
            return Outcome(
                status="graded", rewards={"reward": float(reward)}, reward_valid=True
            )
    return Outcome(status="verifier_failed")


@contextmanager
def _workspace() -> Generator[Path]:
    # The validator overrides the image user and only mounts /tmp writable.
    # Keep the task's absolute paths via image links to the active episode.
    if os.geteuid() == 0 or not PACKAGE.is_dir() or not WORKSPACE.is_symlink():
        raise RuntimeError("run the practice Space in its non-root image")
    with TemporaryDirectory(dir=ACTIVE.parent, prefix="episode-") as path:
        root = Path(path)
        workspace = root / "app"
        (workspace / "out").mkdir(parents=True)
        fruit = workspace / "fruit.txt"
        fruit.write_bytes((PRACTICE / "environment/fruit.txt").read_bytes())
        fruit.chmod(0o444)
        workspace.chmod(0o555)
        (root / "logs/verifier").mkdir(parents=True)
        home = root / "home"
        home.mkdir(mode=0o700)
        ACTIVE.symlink_to(root)
        try:
            yield home
        finally:
            ACTIVE.unlink()
            workspace.chmod(0o700)


async def drive(plan: Manifest, decide: Decide) -> Outcome:
    with _workspace() as root:
        await run_native(
            plan,
            decide,
            package_root=PACKAGE,
            workspace=WORKSPACE,
            root=root,
            instruction=INSTRUCTION,
        )
        events = read_events(root / EVENTS)
        if (
            events.response_ids != ("resp_read", "resp_write", "resp_finish")
            or [t.name for t in events.tools] != ["read", "write"]
            or events.malformed
            or events.duplicates
            or events.unmatched_results
            or any(not t.success or t.settled_at is None for t in events.tools)
        ):
            return Outcome(status="agent_failed")
        return await grade()

"""Explicit integration check against a real, isolated OpenClaw npm installation."""

import asyncio
import json
import os
import signal
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from openclaw_gym.manifest import Manifest
from openclaw_gym.policy import BRIDGE, EVENTS, as_stream, launch, practice
from openclaw_gym.timing import read_events


async def smoke(package_root: Path, root: Path, plan: Manifest) -> None:
    config = {"tools": {"allow": ["read", "write"], "fs": {"workspaceOnly": True}}}
    job = launch(
        plan,
        "Count pear lines in fruit.txt, write the result to out/count.txt.",
        config,
    )
    job_path = root / "job.json"
    job_path.touch(mode=0o600, exist_ok=False)
    job_path.write_text(json.dumps(job))
    workspace = root / "workspace"
    workspace.mkdir()
    (workspace / "fruit.txt").write_text("pear\nlime\npear\n")
    (workspace / "out").mkdir()
    workspace.chmod(0o555)
    child = await asyncio.create_subprocess_exec(
        "node",
        BRIDGE,
        root,
        package_root,
        cwd=workspace,
        env={"PATH": os.environ["PATH"], "HOME": str(root)},
        stdout=asyncio.subprocess.PIPE,
        start_new_session=True,
    )
    try:
        assert child.stdout
        async with asyncio.timeout(120):
            async for line in child.stdout:
                marker, number = line.decode().strip().split()
                assert marker == "gym-request" and number in {"1", "2", "3"}
                request = json.loads((root / f"request-{number}.json").read_bytes())
                assert request["reasoning"]["effort"] == plan.model.thinking
                prior = [
                    item["encrypted_content"]
                    for item in request["input"]
                    if item.get("type") == "reasoning"
                ]
                assert prior == [f"opaque-{i}" for i in range(1, int(number))]
                action = practice(request)
                action["output"].insert(
                    0,
                    {
                        "type": "reasoning",
                        "id": f"rs_{number}",
                        "summary": [
                            {"type": "summary_text", "text": "Check the count."}
                        ],
                        "encrypted_content": f"opaque-{number}",
                    },
                )
                reply = as_stream(action)
                temp = root / "reply.tmp"
                temp.touch(mode=0o600, exist_ok=False)
                temp.write_bytes(reply)
                temp.rename(root / f"reply-{number}.sse")
            assert await child.wait() == 0
    finally:
        if child.returncode is None:
            os.killpg(child.pid, signal.SIGTERM)
            await child.wait()
        workspace.chmod(0o755)
    runtime = json.loads((root / "runtime.json").read_bytes())
    assert runtime["jobAccess"] == {
        "uid": os.geteuid(),
        "gid": os.getegid(),
        "mode": 0o600,
    }
    assert runtime["agentOk"] and runtime["exported"] and runtime["requests"] == 3
    assert (workspace / "out/count.txt").read_text() == "2\n"
    envelope = json.loads((root / "openclaw.txt").read_bytes())
    assert envelope["meta"]["agentMeta"]["agentHarnessId"] == "openclaw"
    evidence = await asyncio.to_thread(read_events, root / EVENTS)
    assert evidence.response_ids == ("resp_read", "resp_write", "resp_finish")
    calls = [tool.name for tool in evidence.tools]
    assert calls == ["read", "write"]
    print("Native OpenClaw smoke passed", runtime, calls)


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        data = json.loads(Path("examples/practice.json").read_bytes())
        data["model"]["thinking"] = "medium"
        version = subprocess.check_output(
            ["node", "-p", "process.versions.node"], text=True
        ).strip()
        data["node_version"] = version
        pinned = Manifest.model_validate_json(json.dumps(data))
        asyncio.run(
            smoke(Path(sys.argv[1]).resolve(), Path(directory).resolve(), pinned)
        )

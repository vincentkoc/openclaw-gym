"""Explicit integration check against a real, isolated OpenClaw npm installation."""

import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from openclaw_gym._native import run_native
from openclaw_gym.manifest import Manifest
from openclaw_gym.policy import EVENTS, practice
from openclaw_gym.timing import read_events


async def smoke(package_root: Path, root: Path, plan: Manifest) -> None:
    workspace = root / "workspace"
    workspace.mkdir()
    (workspace / "fruit.txt").write_text("pear\nlime\npear\n")
    (workspace / "out").mkdir()
    workspace.chmod(0o555)

    number = 0

    async def decide(request):
        nonlocal number
        number += 1
        assert number <= 3
        assert request["reasoning"]["effort"] == plan.model.thinking
        prior = [
            item["encrypted_content"]
            for item in request["input"]
            if item.get("type") == "reasoning"
        ]
        assert prior == [f"opaque-{i}" for i in range(1, number)]
        action = practice(request)
        action["output"].insert(
            0,
            {
                "type": "reasoning",
                "id": f"rs_{number}",
                "summary": [{"type": "summary_text", "text": "Check the count."}],
                "encrypted_content": f"opaque-{number}",
            },
        )
        return action

    try:
        runtime = await run_native(
            plan,
            decide,
            package_root=package_root,
            root=root,
            workspace=workspace,
            instruction="Count pear lines in fruit.txt, write the result to out/count.txt.",
        )
    finally:
        workspace.chmod(0o755)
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
        data = Manifest.practice().model_dump(mode="json")
        data["model"]["thinking"] = "medium"
        version = subprocess.check_output(
            ["node", "-p", "process.versions.node"], text=True
        ).strip()
        data["node_version"] = version
        pinned = Manifest.model_validate_json(json.dumps(data))
        asyncio.run(
            smoke(Path(sys.argv[1]).resolve(), Path(directory).resolve(), pinned)
        )

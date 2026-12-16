"""Opt-in end-to-end checks. Only the policy changes between grader controls."""

import asyncio
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from openclaw_gym.episode import Episode
from openclaw_gym.harbor import HarborDriver
from openclaw_gym.manifest import Manifest
from openclaw_gym.policy import practice
from openclaw_gym.trace import Trace


async def smoke(plan: Manifest, package: Path, output: Path, mode: str) -> None:
    spec = plan.trials[0]
    driver = HarborDriver(plan, spec, package, output)
    async with Episode(plan, spec, driver) as env:
        frame = await env.reset()
        while frame.observation is not None:
            if mode == "cancel":
                break
            reply = practice(frame.observation)
            if mode == "wrong" and reply["id"] == "resp_write":
                reply["output"][0]["arguments"] = json.dumps(
                    {"path": "out/count.txt", "content": "0\n"}
                )
            frame = await env.step(reply)

    assert env.outcome is not None
    print(
        mode,
        env.outcome.status,
        env.outcome.error_type,
        env.elapsed_ms,
        driver.runtimes,
    )
    assert len(driver.runtimes) == 1
    record = driver.runtimes[0]
    assert record.image_id and record.containers_removed
    trace = await asyncio.to_thread(Trace.capture, env)
    path = driver.private / "trace.json"
    await asyncio.to_thread(trace.save, path)
    loaded = await asyncio.to_thread(Trace.load, path)
    assert loaded == trace
    assert loaded.environments[0].image_id == record.image_id
    if mode == "cancel":
        assert list(loaded.replay())[-1].truncated
        assert env.outcome.status == "cancelled"
        assert len(env.turns) == 1 and env.turns[0].response is None
        return

    score = 1.0 if mode == "correct" else 0.0
    assert frame.terminated and not frame.truncated and frame.reward == score
    assert driver.result and driver.result.verifier_result
    assert driver.result.verifier_result.rewards == {"reward": score}
    assert driver.result.agent_result and driver.result.agent_result.metadata
    metadata = driver.result.agent_result.metadata
    assert metadata["uid"] != 0 and not metadata["workspace_writable"]
    assert metadata["runtime"]["requests"] == len(env.turns) == 3
    assert metadata["runtime"]["exported"]
    assert list(loaded.replay())[-1] == frame
    assert await asyncio.to_thread(loaded.export, output / "rows.jsonl") == 3
    evidence = loaded.native
    assert evidence is not None
    assert evidence.summary(env.turns)["response_ids_match"]
    assert not (evidence.malformed or evidence.duplicates or evidence.unmatched_results)
    assert all(tool.success and tool.settled_at for tool in evidence.tools)
    calls = [tool.name for tool in evidence.tools]
    assert calls == ["read", "write"]
    print("Harbor grade", score, "native calls", calls, "non-root, workspace read-only")


if __name__ == "__main__":
    plan = Manifest.model_validate_json(Path("examples/practice.json").read_bytes())
    for mode in (
        ["correct", "wrong", "cancel"] if "--controls" in sys.argv else ["correct"]
    ):
        with TemporaryDirectory() as directory:
            asyncio.run(smoke(plan, Path(sys.argv[1]), Path(directory), mode))

"""Opt-in end-to-end CLI check and policy controls against the same grader."""

import asyncio
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from openclaw_gym.episode import Episode
from openclaw_gym.harbor import HarborDriver
from openclaw_gym.manifest import Manifest
from openclaw_gym.policy import practice, practice_action
from openclaw_gym.trace import Trace

EXAMPLE = Path(__file__).resolve().parents[1] / "examples/practice.json"


def cli(root: Path, *args: str | Path) -> dict:
    result = subprocess.run(
        ["openclaw-gym", *args], cwd=root, check=True, capture_output=True, text=True
    )
    return json.loads(result.stdout)


def positive(package: Path, root: Path) -> Trace:
    cli(root, "init")
    assert Manifest.load(root / "practice.json") == Manifest.load(EXAMPLE)
    output = Path("runs/pears")
    report = cli(
        root, "run", "practice.json", "--package", package.resolve(), "--output", output
    )
    path = root / output / "0001.json"
    trace = Trace.load(path)
    assert report == {"trace": path.name, **trace.summary()}
    assert cli(root, "replay", path) == {"frames": 4, **trace.summary()}
    transitions = root / "rows.jsonl"
    assert cli(root, "export", path, "--output", transitions) == {"transitions": 3}
    rows = [json.loads(row) for row in transitions.read_text().splitlines()]
    assert [r["reward"] for r in rows] == [0.0, 0.0, 1.0]
    assert rows[-1]["terminated"] and len(rows[-1]["episode"]["tools"]) == 2
    return trace


def inbox(package: Path, root: Path) -> Trace:
    from datasets import Dataset, load_from_disk

    output = Path("runs/inbox")
    subprocess.run(
        [
            "openclaw-gym",
            "demo",
            "sqlite",
            "--package",
            package.resolve(),
            "--output",
            output,
        ],
        cwd=root,
        check=True,
    )
    path = root / output / "0001.json"
    trace = Trace.load(path)
    assert trace.manifest.trial().task.name == "examples/inbox"
    assert cli(root, "replay", path) == {"frames": 4, **trace.summary()}
    scores = trace.outcome.rewards
    assert scores and scores["matching_rows"] == 20
    assert 0 < scores["after_steps"] < scores["before_steps"] / 10
    assert scores["reward"] == 1 - scores["after_steps"] / scores["before_steps"]
    dataset = root / output / "dataset"
    report = cli(root, "export", path, "--format", "huggingface", "--output", dataset)
    assert report == {"transitions": 3}
    rows = load_from_disk(str(dataset))
    assert isinstance(rows, Dataset) and str(rows.split) == "train"
    assert list(rows["reward"]) == [0.0, 0.0, scores["reward"]]
    assert rows[2]["terminated"] and rows[2]["episode"]["outcome"]["reward_valid"]
    return trace


async def control(package: Path, output: Path, mode: str) -> Trace:
    plan = await asyncio.to_thread(Manifest.practice)
    spec = plan.trials[0]
    driver = HarborDriver(plan, spec, package, output)
    async with Episode(plan, spec, driver) as env:
        frame = await env.reset()
        while frame.observation is not None:
            if mode == "cancel":
                break
            reply = practice(frame.observation)
            if reply["output"][0].get("name") == "write":
                reply = practice_action("write", 0)
            frame = await env.step(reply)
    trace = await asyncio.to_thread(Trace.capture, env)
    if mode == "wrong":
        assert driver.result and driver.result.verifier_result
        assert driver.result.verifier_result.rewards == {"reward": 0.0}
        assert list(trace.replay())[-1] == frame
    return trace


def verify(trace: Trace, mode: str) -> None:
    print(mode, trace.summary())
    assert len(trace.environments) == 1
    record = trace.environments[0]
    assert record.image_id and record.container_id
    assert record.containers_removed and record.project_removed
    if mode == "cancel":
        assert trace.outcome.status == "cancelled"
        assert len(trace.turns) == 1 and trace.turns[0].response is None
        assert list(trace.replay())[-1].truncated
        return

    assert trace.outcome.status == "graded"
    if mode != "inbox":
        score = 1.0 if mode == "correct" else 0.0
        assert trace.outcome.rewards == {"reward": score}
    metadata = trace.agent_metadata
    assert metadata and metadata["uid"] != 0 and not metadata["workspace_writable"]
    assert metadata["runtime"]["requests"] == len(trace.turns) == 3
    assert metadata["runtime"]["jobAccess"] == {
        "uid": metadata["uid"],
        "gid": metadata["gid"],
        "mode": 0o600,
    }
    assert metadata["runtime"]["exported"]
    evidence = trace.native
    assert evidence is not None
    assert evidence.summary(trace.turns)["response_ids_match"]
    assert not (evidence.malformed or evidence.duplicates or evidence.unmatched_results)
    assert all(tool.success and tool.settled_at for tool in evidence.tools)
    assert [tool.name for tool in evidence.tools] == ["read", "write"]


if __name__ == "__main__":
    package = Path(sys.argv[1])
    with TemporaryDirectory() as directory:
        root = Path(directory)
        verify(positive(package, root), "correct")
        if "--inbox" in sys.argv:
            verify(inbox(package, root), "inbox")
        if "--controls" in sys.argv:
            for mode in ("wrong", "cancel"):
                verify(asyncio.run(control(package, root, mode)), mode)

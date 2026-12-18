"""Choose OpenClaw's read limit by measuring request bytes on synthetic build logs."""

import asyncio
import re
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from openclaw_gym import Decide, Episode, Manifest, Outcome, Payload
from openclaw_gym._native import run_native
from openclaw_gym.policy import EVENTS, _file_action
from openclaw_gym.timing import read_events


def choose(request: Payload, start: int, limit: int | None) -> Payload:
    model = request["model"]
    last = request["input"][-1]
    if last.get("type") != "function_call_output":
        args = {"path": "build.log", "offset": start}
        if limit is not None:
            args["limit"] = limit
        return _file_action(model, "read", args)
    if last["call_id"] == "call_write":
        return _file_action(model, "finish", {})
    failure = re.search(r"^FAIL (test_\w+)$", last["output"], re.MULTILINE)
    if failure:
        return _file_action(
            model, "write", {"path": "out/failure.txt", "content": failure[1] + "\n"}
        )
    if not limit or last["call_id"] != "call_read":
        raise ValueError("no failure found")
    # A short read can miss the failure. Pay for another turn and read the tail.
    retry = _file_action(model, "read", {"path": "build.log", "offset": start + limit})
    retry["id"] = "resp_retry"
    retry["output"][0].update(id="fc_retry", call_id="call_retry")
    return retry


async def measure(
    package: Path, start: int, distance: int, limit: int | None
) -> tuple[int, int]:
    lines = [f"PASS test_case_{i:04d} (17 ms)" for i in range(1, 601)]
    expected = f"test_case_{start + distance:04d}"
    lines[start - 2] = "FAIL test_previous_build"
    lines[start - 1 + distance] = f"FAIL {expected}"
    lines[-1] = "FAIL test_later_case"

    # Reuse the practice runtime pin and limits. Only this driver grades the log.
    plan = Manifest.practice()
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        workspace = root / "workspace"
        (workspace / "out").mkdir(parents=True)
        (workspace / "build.log").write_text("\n".join(lines) + "\n")

        async def grade(decide: Decide) -> Outcome:
            await run_native(
                plan,
                decide,
                package_root=package,
                root=root,
                workspace=workspace,
                instruction=(
                    f"Read build.log starting at line {start}. Write the first failing "
                    "test name followed by a newline to out/failure.txt."
                ),
            )
            answer = (workspace / "out/failure.txt").read_bytes()
            return Outcome(
                status="graded",
                rewards={"reward": float(answer == f"{expected}\n".encode())},
                reward_valid=True,
            )

        env = Episode(plan, plan.trial(), grade)
        workspace.chmod(0o555)
        try:
            end = await env.rollout(lambda request: choose(request, start, limit))
        finally:
            workspace.chmod(0o700)
        if not end.terminated or end.reward != 1:
            raise ValueError(f"incorrect or incomplete log search: {end.info}")
        events = read_events(root / EVENTS)
        reads = 2 if limit is not None and distance >= limit else 1
        if (
            not events.summary(env.turns)["response_ids_match"]
            or [t.name for t in events.tools] != ["read"] * reads + ["write"]
            or any(not t.success or not t.settled_at for t in events.tools)
            or events.malformed
            or events.duplicates
            or events.unmatched_results
        ):
            raise ValueError("incomplete native tool evidence")
        # Include each raw request body, even when it repeats prior tool results.
        size = sum(
            (root / f"request-{i + 1}.json").stat().st_size
            for i in range(len(env.turns))
        )
        return size, reads


async def main(package: Path) -> None:
    scores = {}
    # Each pair gives the first line to read and the distance to the failure.
    for limit in (4, 16, 64, None):
        results = [
            await measure(package, start, distance, limit)
            for start, distance in [(82, 2), (159, 11)]
        ]
        scores[limit] = sum(size for size, _ in results)
        print(
            f"Training  limit={limit}  {scores[limit]:,} bytes  {sum(n for _, n in results)} reads",
            flush=True,
        )
    best = min(scores, key=scores.__getitem__)
    print(f"Selected limit={best}", flush=True)
    before = after = 0
    for start, distance in [(45, 5), (211, 14), (173, 38)]:
        baseline, n = await measure(package, start, distance, None)
        tuned, m = await measure(package, start, distance, best)
        print(
            f"Log at line {start}  {baseline:,} -> {tuned:,} bytes  {n} -> {m} reads  correct",
            flush=True,
        )
        before += baseline
        after += tuned
    print(f"Total request bytes  {before:,} -> {after:,}  ({after / before - 1:+.1%})")


if __name__ == "__main__":
    asyncio.run(main(Path(sys.argv[1]).resolve()))

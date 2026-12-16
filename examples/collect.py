"""Run two independent practice trials, then export each training trace as JSONL."""

import argparse
import asyncio
from pathlib import Path

import openclaw_gym as gym


async def collect(package: Path, output: Path) -> None:
    plan = gym.Manifest.practice()
    second = gym.TrialSpec(id="practice-2", task=plan.trial().task)
    plan = plan.with_trials(plan.trial(), second)
    result = await gym.run(plan, package=package, output=output)
    if not result.ok:
        raise SystemExit("Incomplete run. Check the private traces and Harbor cleanup.")

    for trace in result.traces():
        rows = trace.export(output / f"{trace.trial_id}.jsonl")
        print(trace.trial_id, trace.final.reward, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    asyncio.run(collect(args.package, args.output))

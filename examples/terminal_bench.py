"""Write a single Terminal-Bench 2.0 plan without downloading or running the task."""

import argparse
from pathlib import Path

import openclaw_gym as gym


def plan(model: str) -> gym.Manifest:
    # Pin the revision in the dataset. The standalone task's latest release differs.
    logs = gym.TaskRef(
        source="registry",
        name="terminal-bench/log-summary-date-ranges",
        digest="sha256:bd0eb5e8434840a46c623c8d29c71b4a6d0fc5c7bcbf637b6d1aef36b98f5cc5",
        resources=gym.Resources(cpus=1, memory_mb=2048, storage_mb=10240, gpus=0),
        reward_key="reward",
    )
    return gym.Manifest.terminal_bench(
        trials=(gym.TrialSpec(id="log-summary", task=logs),),
        requested=model,
        resolved=None,
        mode="terminal-bench-task-native-2026-12-16",
        transport="incremental-sse",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Requested OpenAI model ID")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    pinned = plan(args.model)
    args.output.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    pinned.save(args.output, indent=2)
    print(args.output, pinned.digest)

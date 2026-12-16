"""Drive a practice episode through Gymnasium. Requires the gymnasium extra."""

import argparse
from pathlib import Path

import gymnasium

import openclaw_gym as gym


def play(package: Path, output: Path) -> None:
    plan = gym.Manifest.practice()
    episode = gym.make(plan, package=package, output=output)
    output.mkdir(mode=0o700, parents=True)
    try:
        with gymnasium.make(
            "openclaw_gym.gymnasium:OpenClaw-v0", episode=episode
        ) as env:
            request, _ = env.reset(seed=42)
            while True:
                request, reward, terminated, truncated, info = env.step(
                    gym.practice(request)
                )
                if terminated or truncated:
                    print(
                        reward if info["reward_known"] else None,
                        info["outcome"]["status"],
                    )
                    if truncated:
                        raise SystemExit(
                            "Incomplete episode. Inspect the private trace."
                        )
                    break
    finally:
        if episode.outcome is not None:
            gym.Trace.capture(episode).save(output / "trace.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    play(args.package, args.output)

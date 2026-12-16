"""Connect to a loopback OpenEnv worker running the bundled practice plan."""

import argparse

from openenv import GenericEnvClient

import openclaw_gym as gym


def play(port: int) -> None:
    plan = gym.Manifest.practice()
    with GenericEnvClient(
        base_url=f"http://127.0.0.1:{port}", message_timeout_s=1500
    ) as client:
        result = client.reset(manifest=plan.digest)
        while not result.done:
            action = gym.practice(result.observation["request"])
            result = client.step({"response": action})
        print(result.reward, result.observation["outcome"]["status"])
        if result.observation["truncated"]:
            raise SystemExit("Incomplete episode. Inspect the worker's private trace.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    play(parser.parse_args().port)

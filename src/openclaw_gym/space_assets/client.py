"""Play the practice task over one OpenEnv WebSocket session."""

import argparse

from openenv import GenericEnvClient


def play(port: int = 8000, *, space: str | None = None) -> float:
    connection = (
        GenericEnvClient.from_env(space).sync()
        if space
        else GenericEnvClient(
            base_url=f"http://127.0.0.1:{port}", message_timeout_s=180
        )
    )
    with connection as client:
        frame = client.reset()
        for operation in ("read", "write", "finish"):
            if frame.done or frame.observation["next_operation"] != operation:
                raise RuntimeError(
                    f"expected {operation}, got {frame.observation['status']}"
                )
            action: dict[str, str | int] = {"operation": operation}
            if operation == "write":
                action["count"] = frame.observation["result"].splitlines().count("pear")
            frame = client.step(action)
        if (
            not frame.done
            or frame.observation["status"] != "graded"
            or frame.reward is None
        ):
            raise RuntimeError("practice episode ended without a grade")
        return float(frame.reward)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--port", type=int, default=8000, help="local worker port")
    source.add_argument(
        "--space", help="trusted Hugging Face Space ID to run in Docker"
    )
    args = parser.parse_args()
    print("reward", play(args.port, space=args.space))

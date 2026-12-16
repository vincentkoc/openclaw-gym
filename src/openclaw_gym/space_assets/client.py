"""Play the practice task over one OpenEnv WebSocket session."""

import argparse


def add_play_arguments(parser: argparse.ArgumentParser) -> None:
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--port", type=int, default=8000, help="loopback worker port")
    source.add_argument("--space", help="public Hugging Face Space ID (OWNER/NAME)")


def play(port: int = 8000, *, space: str | None = None) -> float:
    """Complete one episode on a running Space without starting another container."""
    try:
        from openenv import GenericEnvClient
    except ModuleNotFoundError as exc:
        if exc.name != "openenv":
            raise
        raise ValueError("install openclaw-gym[openenv] to play a Space") from None

    if space is None:
        if not 1 <= port <= 65535:
            raise ValueError("expected a port between 1 and 65535")
        url = f"http://127.0.0.1:{port}"
    else:
        from huggingface_hub.utils import validate_repo_id
        from openenv.core.utils import hf_space_subdomain

        validate_repo_id(space)
        if "/" not in space:
            raise ValueError("expected a public Space ID in OWNER/NAME form")
        url = f"https://{hf_space_subdomain(space)}.hf.space"

    with GenericEnvClient(base_url=url, message_timeout_s=180) as client:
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
    add_play_arguments(parser)
    args = parser.parse_args()
    print("reward", play(args.port, space=args.space))

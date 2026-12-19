"""Stage one public browser task and two local Ollama plans. No agent runs here."""

import argparse
from pathlib import Path

import openclaw_gym as gym
from openclaw_gym.shellbench import prepare


def stage(output: Path, snapshot: Path | None = None) -> None:
    prepare("e4ecde-t2-browser-form-fix", output, snapshot=snapshot)
    trial = gym.TrialSpec.model_validate_json((output / "trial.json").read_bytes())
    tools = ("read", "write", "edit", "apply_patch", "exec", "process")
    six = gym.Manifest(
        schema_version="openclaw-gym/v1",
        split="evaluation",
        harbor="0.27.0",
        trials=(trial,),
        openclaw=gym.Manifest.practice().openclaw,
        node_version="24.22.3",
        artifact_transfer="safe-directory-modes-v1",
        model=gym.Model(
            provider="ollama",
            requested="qwen3-coder:30b",
            resolved="qwen3-coder:30b",
            thinking="off",
            service_tier=None,
            action_format="ollama-json-v1",
        ),
        workspace_tools=tools,
        limits=gym.Limits(
            agent_sec=420,
            setup_sec=840,
            episode_sec=1500,
            requests=24,
            input_tokens_per_request=30_720,
            output_tokens_per_request=2_048,
            total_tokens=524_288,
        ),
        usd_per_million=None,
    )
    seven = six.with_workspace_tools(*tools, "ls")
    for name, plan in (("seven", seven), ("six", six)):
        plan.check_inputs(output / "tasks")
        path = output / f"{name}.json"
        plan.save(path, indent=2)
        print(path, plan.digest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, help="Read a staged task offline")
    args = parser.parse_args()
    stage(args.output, args.snapshot)

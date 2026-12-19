"""Compare two completed evaluation traces without printing prompts or tool output."""

import argparse
from pathlib import Path

from openclaw_gym import Trace


def report(before: Trace, after: Trace) -> None:
    first, second = before.manifest, after.manifest
    if (
        first.split != "evaluation"
        or not first.workspace_tools
        or not second.workspace_tools
        or first.workspace_tools == second.workspace_tools
        or first.with_workspace_tools(*second.workspace_tools) != second
        or before.trial_id != after.trial_id
    ):
        raise ValueError(
            "Choose the same evaluation trial with only workspace_tools changed."
        )

    def row(trace: Trace) -> str:
        usage = trace.summary()["accounting"]
        if (
            not trace.final.terminated
            or not trace.gateway_receipts
            or usage["held_requests"]
        ):
            raise ValueError("Both trials need a grade and settled gateway usage.")
        if not trace.environments or any(
            not env.project_removed or not env.containers_removed or not env.image_id
            for env in trace.environments
        ):
            raise ValueError(
                "Check the image IDs and project cleanup before comparing."
            )
        count = len(trace.manifest.workspace_tools or ())
        return (
            f"{count:5}  {trace.final.reward:6g}  "
            f"{usage['requests']:8}  {usage['charged_tokens']:6,}"
        )

    def runtime(trace: Trace):
        return [(env.image_id, env.resources) for env in trace.environments]

    left, right = row(before), row(after)
    if runtime(before) != runtime(after):
        raise ValueError("The recorded images or resources differ.")
    served = {
        (turn.response["model"], turn.response["service_tier"])
        for trace in (before, after)
        for turn in trace.turns
        if turn.response
    }
    if len(served) != 1:
        raise ValueError("The served model or tier changed.")
    print("run     tools  reward  requests  tokens")
    print(f"before {left}")
    print(f"after  {right}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    args = parser.parse_args()
    try:
        traces = Trace.load(args.before), Trace.load(args.after)
    except (OSError, ValueError):
        parser.error("Could not load both traces. Inspect the originals privately.")
    try:
        report(*traces)
    except ValueError as error:
        parser.error(str(error))

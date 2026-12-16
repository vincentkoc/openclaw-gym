"""Pin trusted local tasks with the model and limits from a training plan."""

import argparse
from pathlib import Path

import openclaw_gym as gym


def pin(template: Path, tasks: list[Path], output: Path) -> None:
    plan = gym.Manifest.load(template)
    if plan.split != "train":
        raise ValueError("use a training template")
    root = tasks[0].parent.parent
    trials = []
    for i, path in enumerate(tasks, 1):
        task = gym.TaskRef.from_local(path)
        if path.resolve() != task.path(root):
            raise ValueError("use TASKS_DIR/ORG/NAME under one common root")
        trials.append(gym.TrialSpec(id=f"local-{i}", task=task))
    pinned = plan.with_trials(*trials)
    pinned.check_inputs(root)
    pinned.save(output, indent=2)
    print(pinned.digest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--template", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("tasks", nargs="+", type=Path, help="TASKS_DIR/ORG/NAME")
    args = parser.parse_args()
    pin(args.template, args.tasks, args.output)

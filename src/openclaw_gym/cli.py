import argparse
import json
import tarfile
from pathlib import Path

from pydantic import ValidationError

from openclaw_gym.manifest import Manifest


def main() -> None:
    parser = argparse.ArgumentParser(prog="openclaw-gym")
    commands = parser.add_subparsers(dest="command", required=True)
    validate = commands.add_parser("validate", help="check a pinned trial plan")
    validate.add_argument("manifest", type=Path)
    validate.add_argument("--tasks-dir", type=Path)
    validate.add_argument("--package", type=Path)
    args = parser.parse_args()
    try:
        plan = Manifest.model_validate_json(args.manifest.read_bytes())
        plan.check_inputs(args.tasks_dir)
        if args.package:
            plan.openclaw.verify(args.package)
    except ValidationError as exc:
        parser.error(
            str(
                exc.errors(
                    include_input=False, include_context=False, include_url=False
                )
            )
        )
    except (OSError, ValueError, KeyError, tarfile.TarError) as exc:
        parser.error(str(exc))
    print(
        json.dumps(
            {
                "manifest": plan.digest,
                "order": [trial.id for trial in plan.trials],
                "package_checked": args.package is not None,
                "pending_registry_tasks": [
                    t.id for t in plan.trials if t.task.source == "registry"
                ],
            }
        )
    )

"""Run a private serial plan and inspect content-free summaries offline."""

import argparse
import asyncio
import json
import signal
import sys
import tarfile
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import TextIO

from pydantic import ValidationError

from openclaw_gym.episode import Episode
from openclaw_gym.manifest import Manifest
from openclaw_gym.policy import practice
from openclaw_gym.trace import Trace


async def _run(plan: Manifest, args: argparse.Namespace, report: TextIO) -> int:
    from openclaw_gym.harbor import HarborDriver

    # asyncio.run handles Ctrl-C. Give SIGTERM the same Harbor teardown path.
    task = asyncio.current_task()
    assert task is not None
    asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, task.cancel)
    code = 0
    for index, spec in enumerate(plan.trials, 1):
        driver = HarborDriver(plan, spec, args.package, args.output, args.tasks_dir)
        env = Episode(plan, spec, driver)
        try:
            async with env:
                frame = await env.reset()
                while frame.observation is not None:
                    frame = await env.step(practice(frame.observation))
        finally:
            if env.outcome:
                trace = await asyncio.to_thread(Trace.capture, env)
                name = f"{index:04d}.json"
                await asyncio.to_thread(trace.save, args.output / name)
                print(
                    json.dumps({"trace": name, **trace.summary()}),
                    file=report,
                    flush=True,
                )
        if any(runtime.containers_removed is not True for runtime in driver.runtimes):
            return 1  # Do not allocate the next trial with outstanding cleanup.
        if frame.truncated:
            code = 1
    return code


def _dispatch(args: argparse.Namespace) -> int:
    if args.command == "replay":
        trace = Trace.load(args.trace)
        frames = sum(1 for _ in trace.replay())
        print(json.dumps({"frames": frames, **trace.summary()}))
        return 0
    if args.command == "export":
        trace = Trace.load(args.trace)
        print(json.dumps({"transitions": trace.export(args.output)}))
        return 0

    plan = Manifest.model_validate_json(args.manifest.read_bytes())
    plan.check_inputs(args.tasks_dir)
    if args.command == "validate":
        if args.package:
            plan.openclaw.verify(args.package)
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
        return 0

    if (
        plan.split != "train"
        or plan.model.provider != "fixture"
        or plan.model.requested != "fruit-counter-v1"
        or any(t.task.name != "openclaw-gym/fruit-count" for t in plan.trials)
    ):
        raise ValueError(
            "run requires the practice plan. Use the Python API for other policies"
        )
    args.output.mkdir(mode=0o700, parents=True)
    report = sys.stdout
    with (
        (args.output / "runner.log").open("x") as log,
        redirect_stdout(log),
        redirect_stderr(log),
    ):
        return asyncio.run(_run(plan, args, report))


def main() -> None:
    parser = argparse.ArgumentParser(prog="openclaw-gym")
    commands = parser.add_subparsers(dest="command", required=True)
    validate = commands.add_parser("validate", help="check a pinned trial plan")
    run = commands.add_parser("run", help="run a serial Harbor practice plan")
    for command in (validate, run):
        command.add_argument("manifest", type=Path)
        command.add_argument("--tasks-dir", type=Path)
        command.add_argument("--package", type=Path, required=command is run)
    run.add_argument("--output", type=Path, required=True, help="new private directory")
    replay = commands.add_parser("replay", help="replay decision frames offline")
    export = commands.add_parser("export", help="write private training transitions")
    for command in (replay, export):
        command.add_argument("trace", type=Path)
    export.add_argument("--output", type=Path, required=True, help="new JSONL file")

    args = parser.parse_args()
    try:
        code = _dispatch(args)
    except ValidationError as exc:
        parser.error(
            str(
                exc.errors(
                    include_input=False, include_context=False, include_url=False
                )
            )
        )
    except FileExistsError:
        parser.error("output already exists. Choose a fresh path")
    except (OSError, ValueError, KeyError, tarfile.TarError) as exc:
        parser.error(str(exc))
    except KeyboardInterrupt:
        code = 130
    except asyncio.CancelledError:
        code = 143
    if code:
        print(
            "Run incomplete. Check the private trace and Harbor logs in the output directory.",
            file=sys.stderr,
        )
        raise SystemExit(code)

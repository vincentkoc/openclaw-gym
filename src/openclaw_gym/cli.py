"""Run a private serial plan and inspect content-free summaries offline."""

import argparse
import asyncio
import json
import os
import signal
import sys
import tarfile
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import TextIO

from pydantic import ValidationError

from openclaw_gym.episode import Decide, Episode, Payload
from openclaw_gym.gateway import ResponsesPolicy
from openclaw_gym.manifest import Manifest
from openclaw_gym.policy import practice
from openclaw_gym.trace import Trace


async def _practice(observation: Payload) -> Payload:
    return practice(observation)


async def _run(
    plan: Manifest, args: argparse.Namespace, report: TextIO, policies: list[Decide]
) -> int:
    from openclaw_gym.harbor import HarborDriver

    # asyncio.run handles Ctrl-C. Give SIGTERM the same Harbor teardown path.
    task = asyncio.current_task()
    assert task is not None
    asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, task.cancel)
    code = 0
    for index, spec in enumerate(plan.trials, 1):
        driver = HarborDriver(
            plan,
            spec,
            args.package,
            args.output,
            args.tasks_dir,
            exporter_package=args.exporter_package if plan.evaluation else None,
        )
        env = Episode(plan, spec, driver)
        try:
            frame = await env.rollout(policies[index - 1])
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
        if not driver.cleanup_confirmed:
            return 1  # Do not allocate the next trial with outstanding cleanup.
        if frame.truncated:
            if args.gateway or (frame.info and frame.info.status == "policy_failed"):
                return 1
            code = 1
    return code


def _dispatch(args: argparse.Namespace) -> int:
    if args.command == "init":
        plan = Manifest.practice()
        plan.save(args.output, indent=2)
        print(json.dumps({"manifest": plan.digest, "order": [plan.trial().id]}))
        return 0
    if args.command == "replay":
        trace = Trace.load(args.trace)
        frames = sum(1 for _ in trace.replay())
        print(json.dumps({"frames": frames, **trace.summary()}))
        return 0
    if args.command == "export":
        trace = Trace.load(args.trace)
        if args.format == "huggingface":
            try:
                from openclaw_gym.huggingface import save_dataset
            except ModuleNotFoundError as exc:
                if exc.name != "datasets":
                    raise
                raise ValueError(
                    "install openclaw-gym[huggingface] to export a Dataset"
                ) from None
            count = save_dataset([trace], args.output)
        else:
            count = trace.export(args.output)
        print(json.dumps({"transitions": count}))
        return 0

    plan = Manifest.load(args.manifest)
    plan.check_exporter(args.exporter_package, required=args.command == "run")
    plan.check_inputs(args.tasks_dir)
    if args.command == "validate":
        if args.package:
            plan.openclaw.verify(args.package)
        pending = [t.id for t in plan.trials if t.task.source == "registry"]
        resolved = []
        if args.resolve_tasks and pending:
            from openclaw_gym.harbor import resolve_registry

            resolved = asyncio.run(resolve_registry(plan))
            pending = []
        status = {
            "manifest": plan.digest,
            "order": [trial.id for trial in plan.trials],
            "package_checked": args.package is not None,
            "pending_registry_tasks": pending,
            "resolved_registry_tasks": resolved,
        }
        if plan.evaluation:
            status.update(
                evaluation=plan.evaluation.model_dump(),
                exporter_checked=args.exporter_package is not None,
            )
        print(json.dumps(status))
        return 0

    policies: list[Decide]
    if args.gateway:
        if plan.model.provider == "fixture":
            raise ValueError("choose the actual model provider before using a gateway")
        # Remove these trial-only credentials before importing the Harbor driver
        # or spawning any of its subprocesses. No ambient provider key fallback.
        policies = [
            ResponsesPolicy(
                args.gateway, os.environ.pop(f"OPENCLAW_GYM_TOKEN_{i}", None)
            )
            for i in range(1, len(plan.trials) + 1)
        ]
    elif (
        plan.split == "train"
        and plan.model.provider == "fixture"
        and plan.model.requested == "fruit-counter-v1"
        and all(t.task.name == "openclaw-gym/fruit-count" for t in plan.trials)
    ):
        policies = [_practice] * len(plan.trials)
    else:
        raise ValueError("supply --gateway for this policy or use the practice plan")
    args.output.mkdir(mode=0o700, parents=True)
    report = sys.stdout
    with (
        (args.output / "runner.log").open("x") as log,
        redirect_stdout(log),
        redirect_stderr(log),
    ):
        return asyncio.run(_run(plan, args, report, policies))


def main() -> None:
    parser = argparse.ArgumentParser(prog="openclaw-gym")
    commands = parser.add_subparsers(dest="command", required=True)
    init = commands.add_parser("init", help="write the bundled practice plan offline")
    init.add_argument(
        "--output",
        type=Path,
        default=Path("practice.json"),
        help="new plan file (default: practice.json)",
    )
    validate = commands.add_parser("validate", help="check a pinned trial plan")
    validate.add_argument(
        "--resolve-tasks",
        action="store_true",
        help="fetch and verify pinned registry tasks without starting a trial",
    )
    run = commands.add_parser("run", help="run a serial Harbor plan")
    for command in (validate, run):
        command.add_argument("manifest", type=Path)
        command.add_argument("--tasks-dir", type=Path)
        command.add_argument("--package", type=Path, required=command is run)
        command.add_argument(
            "--exporter-package",
            type=Path,
            help="pinned OpenClaw ATIF tarball for Terminal-Bench mode",
        )
    run.add_argument("--output", type=Path, required=True, help="new private directory")
    run.add_argument("--gateway", help="full URL of a host-side Responses gateway")
    replay = commands.add_parser("replay", help="replay decision frames offline")
    export = commands.add_parser("export", help="write private training transitions")
    for command in (replay, export):
        command.add_argument("trace", type=Path)
    export.add_argument("--format", choices=("jsonl", "huggingface"), default="jsonl")
    export.add_argument(
        "--output",
        type=Path,
        required=True,
        help="new JSONL file or local dataset directory",
    )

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

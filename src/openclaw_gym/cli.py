"""Run a private serial plan and inspect content-free summaries offline."""

import argparse
import asyncio
import json
import os
import signal
import sys
import tarfile
from collections.abc import Callable
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from pydantic import ValidationError

from openclaw_gym.episode import Payload
from openclaw_gym.gateway import ResponsesPolicy
from openclaw_gym.manifest import Manifest, Resources
from openclaw_gym.policy import practice, practice_action
from openclaw_gym.runner import PreparedRun, RunResult, demo, prepare_run, validate
from openclaw_gym.space_assets.client import add_play_arguments, play
from openclaw_gym.trace import Trace


def run_command(
    plan: Manifest,
    *,
    package: Path,
    output: Path,
    tasks_dir: Path | None = None,
    exporter_package: Path | None = None,
    gateway: str | None = None,
) -> int:
    """Run with CLI signal handling, private logs and JSON-lines reporting."""
    policies = None
    if gateway is not None:
        # Consume trial-only credentials before loading or spawning the driver.
        policies = {
            spec.id: ResponsesPolicy(
                gateway, os.environ.pop(f"OPENCLAW_GYM_TOKEN_{i}", None)
            )
            for i, spec in enumerate(plan.trials, 1)
        }
    elif plan.split == "train" and plan.model.provider == "fixture":
        from openclaw_gym.examples import sqlite

        if plan.model.requested == sqlite.MODEL and plan == sqlite.plan():
            policies = sqlite.policy(sqlite.winners(asyncio.run(sqlite.train())))
    prepared = prepare_run(
        plan,
        package=package,
        output=output,
        tasks_dir=tasks_dir,
        exporter_package=exporter_package,
        policy=policies,
    )
    stdout = sys.stdout

    def report(path: Path, trace: Trace) -> None:
        print(
            json.dumps({"trace": path.name, **trace.summary()}), file=stdout, flush=True
        )

    return 0 if _execute(prepared, report).ok else 1


def _execute(
    prepared: PreparedRun, report: Callable[[Path, Trace], None] | None = None
) -> RunResult:
    async def execute() -> RunResult:
        # asyncio.run handles Ctrl-C. Give SIGTERM the same Harbor teardown path.
        task = asyncio.current_task()
        assert task is not None
        asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, task.cancel)
        return await prepared.execute(report)

    with (
        (prepared.output / "runner.log").open("x") as log,
        redirect_stdout(log),
        redirect_stderr(log),
    ):
        return asyncio.run(execute())


def _demo(count: int | None) -> None:
    def choose(request: Payload) -> Payload:
        reply = practice(request)
        if reply["output"][0].get("name") == "write":
            fruit = request["input"][-1]["output"].splitlines()
            print("read fruit.txt ->", ", ".join(fruit))
            if count is not None:
                reply = practice_action("write", count)
            args = json.loads(reply["output"][0]["arguments"])
            print("write out/count.txt ->", args["content"].strip())
        return reply

    frame = asyncio.run(demo().rollout(choose))
    if frame.truncated:
        assert frame.info is not None
        raise ValueError(f"practice simulation stopped ({frame.info.status})")
    print("simulated reward", frame.reward)


def _sqlite_demo(args: argparse.Namespace) -> int:
    from openclaw_gym.examples import sqlite

    if args.count is not None:
        raise ValueError("--count is only for the fruit demo")
    if (args.output is None) != (args.package is None):
        raise ValueError("supply both --package and --output to run OpenClaw")

    scores = asyncio.run(sqlite.train())
    sqlite.show_scores(scores)
    choices = sqlite.winners(scores)
    policy = sqlite.policy(choices)
    if args.package is None:
        env = sqlite.episode("mailbox")
        end = asyncio.run(env.rollout(policy))
        assert end.info is not None
        sqlite.show_result(end.info, env.turns)
    else:
        prepared = prepare_run(
            sqlite.plan(),
            package=args.package,
            output=args.output,
            tasks_dir=sqlite.TASKS,
            exporter_package=None,
            policy=policy,
        )
        result = _execute(prepared)
        if not result.ok:
            return 1
        (trace,) = result.traces()
        sqlite.show_result(trace.outcome, trace.turns)
        print(f"Saved private OpenClaw trace {result.trace_paths[0].name}")
    return 0


def _dispatch(args: argparse.Namespace) -> int:
    if args.command == "skill":
        directory = Path(__file__).with_name("skills") / "openclaw-gym"
        if args.path:
            print(directory)
        else:
            print((directory / "SKILL.md").read_text(encoding="utf-8"), end="")
        return 0
    if args.command == "demo":
        if args.example == "sqlite":
            return _sqlite_demo(args)
        _demo(args.count)
        return 0
    if args.command == "hf":
        from openclaw_gym import hub

        if args.action == "play":
            try:
                reward = play(args.port, space=args.space)
            except RuntimeError as exc:
                raise ValueError(f"OpenEnv practice failed: {exc}") from exc
            print(json.dumps({"status": "graded", "reward": reward}))
        elif args.action in ("dataset", "space"):
            export = hub.export_space if args.action == "space" else hub.export_practice
            task = export(args.output)
            print(json.dumps({"task_digest": task.digest}))
        elif args.action == "validate":
            print(json.dumps(hub.validate_space(args.space)))
        elif args.action == "bundle":
            print(json.dumps(asyncio.run(hub.export_bundle(args.output))))
        elif args.action == "shellbench":
            from openclaw_gym.shellbench import prepare

            resources = None
            if args.resources:
                cpu, memory, storage = args.resources
                resources = Resources(
                    cpus=float(cpu),
                    memory_mb=int(memory),
                    storage_mb=int(storage),
                    gpus=0,
                )
            report = prepare(
                args.task,
                args.output,
                snapshot=args.snapshot,
                resources=resources,
                plan=Manifest.load(args.plan) if args.plan else None,
            )
            print(json.dumps(report))
        else:
            source = Path(args.source)
            if args.revision is not None or not source.is_dir():
                source = args.source
            plan = hub.load_practice(
                source, args.output, revision=args.revision, task_name=args.task
            )
            print(
                json.dumps(
                    {"manifest": plan.digest, "task_digest": plan.trial().task.digest}
                )
            )
        return 0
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
    if args.command == "validate":
        status = asyncio.run(
            validate(
                plan,
                package=args.package,
                tasks_dir=args.tasks_dir,
                exporter_package=args.exporter_package,
                resolve_tasks=args.resolve_tasks,
            )
        )
        print(json.dumps(status))
        return 0

    return run_command(
        plan,
        package=args.package,
        output=args.output,
        tasks_dir=args.tasks_dir,
        exporter_package=args.exporter_package,
        gateway=args.gateway,
    )


def main() -> None:
    parser = argparse.ArgumentParser(prog="openclaw-gym")
    commands = parser.add_subparsers(dest="command", required=True)
    skill = commands.add_parser(
        "skill", help="read the bundled OpenClaw training skill"
    )
    skill.add_argument(
        "--path",
        action="store_true",
        help="print the directory for openclaw skills install",
    )
    example = commands.add_parser(
        "demo",
        help="run 'demo sqlite' to tune an inbox query or 'demo' for the fruit task",
    )
    example.add_argument(
        "--count", type=int, help="write this number instead of the policy's answer"
    )
    sqlite = example.add_subparsers(dest="example").add_parser(
        "sqlite", help="learn an index choice from measured SQLite work"
    )
    sqlite.add_argument(
        "--package",
        type=Path,
        help="run the learned policy in OpenClaw with this tarball",
    )
    sqlite.add_argument(
        "--output", type=Path, help="new directory for the private Harbor run"
    )
    hf = commands.add_parser(
        "hf", help="work with Hugging Face datasets and OpenEnv Spaces"
    )
    actions = hf.add_subparsers(dest="action", required=True)
    dataset = actions.add_parser(
        "dataset", help="stage a Harbor dataset without uploading"
    )
    bundle = actions.add_parser(
        "bundle", help="stage two training tasks, a Space and synthetic Parquet samples"
    )
    space = actions.add_parser(
        "space", help="stage a standalone OpenEnv Docker Space and client"
    )
    actions.add_parser(
        "validate", help="check a freshly staged practice Space offline"
    ).add_argument("space", type=Path, help="directory created by hf space")
    add_play_arguments(
        actions.add_parser("play", help="play a running local or public practice Space")
    )
    load = actions.add_parser(
        "load", help="load an exact local or pinned Hub practice task"
    )
    load.add_argument("source", help="local dataset directory or Hub dataset ID")
    load.add_argument("--task", choices=("fruit-count", "inbox"), default="fruit-count")
    load.add_argument("--revision", help="full dataset commit SHA for a Hub download")
    benchmark = actions.add_parser(
        "shellbench", help="prepare one public ShellBench task for evaluation"
    )
    benchmark.add_argument("--task", required=True, help="public task directory name")
    benchmark.add_argument("--snapshot", type=Path, help="use a local release offline")
    benchmark.add_argument(
        "--plan", type=Path, help="reuse settings from a general evaluation plan"
    )
    benchmark.add_argument(
        "--resources",
        nargs=3,
        metavar=("CPUS", "MEMORY_MIB", "STORAGE_MIB"),
        help="allocation for tasks without declarations",
    )
    for action in (dataset, space, load, bundle, benchmark):
        action.add_argument(
            "--output", type=Path, required=True, help="new local directory"
        )
    init = commands.add_parser("init", help="write the bundled practice plan offline")
    init.add_argument(
        "--output",
        type=Path,
        default=Path("practice.json"),
        help="new plan file (default: practice.json)",
    )
    check = commands.add_parser("validate", help="check a pinned trial plan")
    check.add_argument(
        "--resolve-tasks",
        action="store_true",
        help="fetch and verify pinned registry tasks without starting a trial",
    )
    run = commands.add_parser("run", help="run a serial Harbor plan")
    for command in (check, run):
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

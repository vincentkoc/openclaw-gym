"""Construct a practice or Harbor episode, or run a plan serially."""

import asyncio
import json
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path

from openclaw_gym.episode import Decide, Episode, Outcome, Payload, Policy
from openclaw_gym.gateway import ResponsesPolicy
from openclaw_gym.manifest import Manifest
from openclaw_gym.policy import practice
from openclaw_gym.trace import Trace

type Policies = Policy | Mapping[str, Policy]


@dataclass(frozen=True)
class RunResult:
    """A zero grade is a completed trial. Truncation or uncertain cleanup fails a run."""

    ok: bool
    trace_paths: tuple[Path, ...]

    def traces(self) -> Iterator[Trace]:
        """Load recorded attempts in plan order without retaining all their payloads."""
        return (Trace.load(path) for path in self.trace_paths)


def _check_files(
    plan: Manifest,
    tasks_dir: str | Path | None,
    exporter_package: str | Path | None,
    *,
    running: bool,
) -> tuple[Path | None, Path | None]:
    tasks = Path(tasks_dir) if tasks_dir is not None else None
    exporter = Path(exporter_package) if exporter_package is not None else None
    plan.check_exporter(exporter, required=running)
    plan.check_inputs(tasks)
    return tasks, exporter


async def validate(
    plan: Manifest,
    *,
    package: str | Path | None = None,
    tasks_dir: str | Path | None = None,
    exporter_package: str | Path | None = None,
    resolve_tasks: bool = False,
) -> dict[str, object]:
    """Check inputs without starting a trial. Registry downloads require opt-in."""
    await asyncio.to_thread(
        _check_files, plan, tasks_dir, exporter_package, running=False
    )
    if package is not None:
        await asyncio.to_thread(plan.openclaw.verify, Path(package))
    pending = [t.id for t in plan.trials if t.task.source == "registry"]
    resolved = []
    if resolve_tasks and pending:
        from openclaw_gym.harbor import resolve_registry

        resolved = await resolve_registry(plan)
        pending = []
    status: dict[str, object] = {
        "manifest": plan.digest,
        "order": [trial.id for trial in plan.trials],
        "package_checked": package is not None,
        "pending_registry_tasks": pending,
        "resolved_registry_tasks": resolved,
    }
    if plan.evaluation:
        status.update(
            evaluation=plan.evaluation.model_dump(),
            exporter_checked=exporter_package is not None,
        )
    return status


def demo() -> Episode:
    """Simulate the bundled fruit task in memory, without OpenClaw or a Harbor trace."""
    plan = Manifest.practice()
    plan.check_inputs()
    trial = plan.trial()
    task = trial.task.path(None)
    instruction = (task / "instruction.md").read_text()
    fruit = (task / "environment/fruit.txt").read_text()
    expected = f"{fruit.splitlines().count('pear')}\n"
    return _file_episode(
        plan,
        instruction,
        "fruit.txt",
        fruit,
        "out/count.txt",
        lambda written: {trial.task.reward_key: float(written == expected)},
    )


def _file_episode(
    plan: Manifest,
    instruction: str,
    source: str,
    contents: str,
    destination: str,
    grade: Callable[[str | None], dict[str, float]],
) -> Episode:
    """Give an offline policy one readable input and one in-memory output."""

    async def simulate(decide: Decide) -> Outcome:
        history: list[Payload] = [{"role": "user", "content": instruction}]
        written = None
        while True:
            reply = await decide({"model": plan.model.requested, "input": history})
            match reply["output"]:
                case [{"type": "message"}]:
                    return Outcome(
                        status="graded",
                        rewards=await asyncio.to_thread(grade, written),
                        reward_valid=True,
                    )
                case [
                    {
                        "type": "function_call",
                        "call_id": str(call_id),
                        "name": name,
                        "arguments": str(raw),
                    } as call
                ]:
                    try:
                        args = json.loads(raw)
                    except json.JSONDecodeError:
                        return Outcome(status="invalid_response")
                case _:
                    return Outcome(status="invalid_response")

            # Tool paths are simulated names only. Never open a path from a policy.
            match name, args:
                case "read", {"path": path} if path == source:
                    result = contents
                case "write", {"path": path, "content": str(content)} if (
                    path == destination
                ):
                    written = content
                    result = "ok"
                case _:
                    return Outcome(status="invalid_response")
            history.append(call)
            history.append(
                {"type": "function_call_output", "call_id": call_id, "output": result}
            )

    return Episode(plan, plan.trial(), simulate)


def make(
    plan: Manifest,
    *,
    package: str | Path,
    output: str | Path,
    trial_id: str | None = None,
    tasks_dir: str | Path | None = None,
    exporter_package: str | Path | None = None,
) -> Episode:
    """Bind a trial and driver. Only reset or rollout starts a Harbor attempt."""
    from openclaw_gym.harbor import HarborDriver

    spec = plan.trial(trial_id)
    driver = HarborDriver(
        plan,
        spec,
        Path(package),
        Path(output),
        Path(tasks_dir) if tasks_dir is not None else None,
        exporter_package=Path(exporter_package)
        if exporter_package is not None
        else None,
    )
    return Episode(plan, spec, driver)


def _policies(plan: Manifest, policy: Policies | None) -> tuple[Policy, ...]:
    ids = [spec.id for spec in plan.trials]
    if policy is None:
        policy = practice
    if isinstance(policy, Mapping):
        if set(policy) != set(ids):
            raise ValueError("supply exactly one policy per trial ID")
        policies = tuple(policy[name] for name in ids)
    else:
        if len(ids) > 1 and isinstance(policy, ResponsesPolicy):
            raise ValueError("supply gateway policies by trial ID")
        policies = (policy,) * len(ids)
    for spec, decide in zip(plan.trials, policies, strict=True):
        if not callable(decide):
            raise TypeError("expected a callable policy")
        if decide is practice and not (
            plan.split == "train"
            and plan.model.provider == "fixture"
            and plan.model.requested == "fruit-counter-v1"
            and spec.task.name == "openclaw-gym/fruit-count"
        ):
            raise ValueError(
                "supply a policy (--gateway in the CLI) or use the practice plan"
            )
        if isinstance(decide, ResponsesPolicy) and plan.model.provider == "fixture":
            raise ValueError("choose the actual model provider before using a gateway")
        if plan.incremental and not isinstance(decide, ResponsesPolicy):
            raise ValueError(
                "incremental evaluation requires a Responses gateway rollout"
            )
    return policies


def _record(episode: Episode, path: Path) -> Trace:
    trace = Trace.capture(episode)
    trace.save(path)
    return trace


@dataclass(frozen=True)
class PreparedRun:
    """A validated serial plan. The CLI owns its process logs and signal handlers."""

    plan: Manifest
    package: Path
    output: Path
    tasks_dir: Path | None
    exporter_package: Path | None
    policies: tuple[Policy, ...]

    async def execute(
        self, report: Callable[[Path, Trace], None] | None = None
    ) -> RunResult:
        from openclaw_gym.harbor import HarborDriver

        ok = True
        paths = []
        trials = zip(self.plan.trials, self.policies, strict=True)
        for index, (spec, policy) in enumerate(trials, 1):
            episode = make(
                self.plan,
                trial_id=spec.id,
                package=self.package,
                output=self.output,
                tasks_dir=self.tasks_dir,
                exporter_package=self.exporter_package,
            )
            try:
                frame = await episode.rollout(policy)
            finally:
                # Preserve the last attempt even when the caller cancels the run.
                if episode.outcome is not None:
                    path = self.output / f"{index:04d}.json"
                    trace = await asyncio.to_thread(_record, episode, path)
                    paths.append(path)
                    if report is not None:
                        report(path, trace)
            assert isinstance(episode.driver, HarborDriver)
            if not episode.driver.cleanup_confirmed:
                ok = False
                break
            if frame.truncated:
                ok = False
                if policy is not practice or (
                    frame.info and frame.info.status == "policy_failed"
                ):
                    break
        return RunResult(ok, tuple(paths))


def prepare_run(
    plan: Manifest,
    *,
    package: str | Path,
    output: str | Path,
    policy: Policies | None,
    tasks_dir: str | Path | None,
    exporter_package: str | Path | None,
) -> PreparedRun:
    """Check every policy and local task before creating the private output root."""
    tasks, exporter = _check_files(plan, tasks_dir, exporter_package, running=True)
    policies = _policies(plan, policy)
    root = Path(output).absolute()
    root.mkdir(mode=0o700, parents=True)
    return PreparedRun(plan, Path(package), root, tasks, exporter, policies)


async def run(
    plan: Manifest,
    *,
    package: str | Path,
    output: str | Path,
    policy: Policies | None = None,
    tasks_dir: str | Path | None = None,
    exporter_package: str | Path | None = None,
) -> RunResult:
    """Run in manifest order, saving a numbered trace after each attempt.

    Use a fresh output directory. Supply a policy or a mapping keyed by
    trial ID. Only the fruit-count practice fixture has a default policy.
    """
    prepared = await asyncio.to_thread(
        prepare_run,
        plan,
        package=package,
        output=output,
        policy=policy,
        tasks_dir=tasks_dir,
        exporter_package=exporter_package,
    )
    return await prepared.execute()

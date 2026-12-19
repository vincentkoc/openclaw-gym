"""Use Harbor's trial lifecycle for both training and held-out evaluations."""

import asyncio
import tarfile
from pathlib import Path
from uuid import uuid4

from harbor.models.task.task import Task
from harbor.models.trial.config import (
    AgentConfig,
    EnvironmentConfig,
    ResourceMode,
    TaskConfig,
    TrialConfig,
)
from harbor.models.trial.result import TrialResult
from harbor.tasks.client import TaskClient
from harbor.trial.hooks import TrialEvent, TrialHookEvent
from harbor.trial.trial import Trial

from openclaw_gym.agent import PolicyAgent
from openclaw_gym.episode import Decide, Outcome, Status
from openclaw_gym.manifest import Manifest, Resources, TaskRef, TrialSpec
from openclaw_gym.runtime import Runtime, observe


def task_config(task: TaskRef, tasks_dir: Path | None) -> TaskConfig:
    if task.source == "registry":
        return TaskConfig(name=task.name, ref=task.digest)
    return TaskConfig(path=task.path(tasks_dir))


async def resolve_registry(plan: Manifest) -> list[dict[str, object]]:
    """Check pinned registry content before allocating any environments."""
    client = TaskClient()
    verified: dict[TaskRef, Resources | None] = {}
    rows: list[dict[str, object]] = []
    for spec in plan.trials:
        ref = spec.task
        if ref.source != "registry":
            continue
        if ref not in verified:
            task_id = task_config(ref, None).get_task_id()
            try:
                batch = await client.download_tasks(task_ids=[task_id])
            except (ExceptionGroup, OSError, ValueError, RuntimeError) as exc:
                raise ValueError(
                    f"Harbor could not resolve trial {spec.id} ({type(exc).__name__})"
                ) from None
            # A directory under a digest in the cache still needs a content check.
            task = Task(batch.results[0].path)
            verified[ref] = await asyncio.to_thread(ref.verify, task)
        verifier = verified[ref]
        row: dict[str, object] = {
            "trial": spec.id,
            "digest": ref.digest,
            "agent_resources": ref.resources.model_dump(),
            "verifier_resources": verifier.model_dump() if verifier else None,
        }
        if plan.evaluation:
            row.update(
                effective_agent_resources=plan.evaluation.resources(
                    ref.resources
                ).model_dump(),
                effective_verifier_resources=plan.evaluation.resources(
                    verifier
                ).model_dump()
                if verifier
                else None,
            )
        rows.append(row)
    return rows


def outcome(result: TrialResult, agent_error: bool) -> Outcome:
    rewards = result.verifier_result.rewards if result.verifier_result else None
    error = result.exception_info.exception_type if result.exception_info else None
    status: Status
    if error and error.endswith("TimeoutError"):
        status = "timeout"
    elif not result.agent_execution:
        status = "setup_failed"
    elif error:
        status = (
            "agent_failed"
            if agent_error or result.verifier is None
            else "verifier_failed"
        )
    elif not result.reward_valid:
        status = "verifier_failed"
    else:
        status = "graded"
    return Outcome(
        status=status,
        rewards=rewards,
        reward_valid=result.reward_valid,
        error_type=error,
    )


class HarborDriver:
    """Create a distinct Harbor trial, logs and Docker project on every reset."""

    def __init__(
        self,
        plan: Manifest,
        spec: TrialSpec,
        package: Path,
        output: Path,
        tasks_dir: Path | None = None,
        *,
        exporter_package: Path | None = None,
    ):
        if spec not in plan.trials:
            raise ValueError("trial is not in the manifest")
        self.plan, self.spec = plan, spec
        self.package = package.resolve()
        self.exporter_package = exporter_package.resolve() if exporter_package else None
        self.output = output.resolve()
        self.tasks_dir = tasks_dir
        self._task = task_config(spec.task, tasks_dir)
        self.result: TrialResult | None = None
        self.agent_logs: Path | None = None
        self.runtimes: list[Runtime] = []

    @property
    def cleanup_confirmed(self) -> bool:
        return all(record.project_removed is True for record in self.runtimes)

    def require_cleanup(self) -> None:
        if not self.cleanup_confirmed:
            raise RuntimeError("Harbor cleanup unconfirmed, reconcile before reset")

    def config(self) -> TrialConfig:
        model = self.plan.model
        name = f"gym-{uuid4().hex}"
        route = f"openai/{model.requested}"
        provider = {"apiKey": "local-gym", "baseUrl": "http://127.0.0.1/v1"}
        native: dict[str, object] = {"models": {"providers": {"openai": provider}}}
        if tools := self.plan.workspace_tools:
            # Native read and exec can imply skills_read and apply_patch. Tool
            # search would also add a dispatcher outside the selected tools.
            deny = ["skills_read"]
            if "apply_patch" not in tools:
                deny.append("apply_patch")
            native["tools"] = {"allow": list(tools), "deny": deny, "toolSearch": False}
        environment = EnvironmentConfig(
            import_path="openclaw_gym.runtime:ObservedDocker", delete=True
        )
        if self.spec.task.source == "shellbench":
            # The public release includes legacy tasks without resource declarations.
            allocation = self.spec.task.resources
            environment.override_cpus = allocation.cpus
            environment.override_memory_mb = allocation.memory_mb
            environment.override_storage_mb = allocation.storage_mb
            environment.cpu_enforcement_policy = ResourceMode.LIMIT
            environment.memory_enforcement_policy = ResourceMode.LIMIT
        if self.plan.evaluation:
            if not self.plan.evaluation.task_native:
                # Harbor copies these overrides into the separate verifier.
                limits = self.plan.evaluation.resources(self.spec.task.resources)
                environment.override_cpus = limits.cpus
                environment.override_memory_mb = limits.memory_mb
                environment.override_gpus = limits.gpus
            environment.cpu_enforcement_policy = ResourceMode.LIMIT
            environment.memory_enforcement_policy = ResourceMode.LIMIT
            provider["api"] = "openai-responses"
            settings = {
                "agentRuntime": {"id": "openclaw"},
                "params": {"serviceTier": model.service_tier},
            }
            native["agents"] = {"defaults": {"models": {route: settings}}}
        return TrialConfig(
            task=self._task.model_copy(),
            trial_name=name,
            trials_dir=self.output / name / "harbor",
            agent=AgentConfig(
                import_path="openclaw_gym.agent:PolicyAgent",
                model_name=route,
                max_timeout_sec=self.plan.limits.agent_sec,
                override_setup_timeout_sec=self.plan.limits.setup_sec,
                kwargs={
                    "version": self.plan.openclaw.version,
                    "reasoning_effort": model.thinking,
                    "openclaw_config": native,
                    **({"disable_web_search": True} if self.plan.evaluation else {}),
                },
            ),
            environment=environment,
        )

    async def __call__(self, decide: Decide) -> Outcome:
        self.require_cleanup()
        self.result = None
        self.agent_logs = None
        self.runtimes = []
        config = self.config()
        self.private = config.trials_dir.parent
        await asyncio.to_thread(self.private.mkdir, mode=0o700, parents=True)
        self.plan.check_runtime()
        try:
            await asyncio.to_thread(
                self.plan.check_exporter, self.exporter_package, required=True
            )
            await asyncio.to_thread(self.plan.openclaw.verify, self.package)
            trial = await Trial.create(config)
        except (KeyError, tarfile.TarError, ExceptionGroup) as exc:
            return Outcome(status="setup_failed", error_type=type(exc).__name__)
        if not isinstance(trial.agent, PolicyAgent):
            raise TypeError("expected gym policy agent")
        self.agent_logs = trial.paths.agent_dir
        trial.agent.plan = self.plan
        trial.agent.package = self.package
        trial.agent.exporter_package = self.exporter_package
        trial.agent.private = self.private
        trial.agent.decide = decide

        def verify_declaration() -> None:
            # Harbor applies overrides in place to the agent's task config.
            # Check the declaration against the same bytes covered by the digest.
            task = trial.task
            if self.plan.evaluation or self.spec.task.source == "shellbench":
                task = Task(task.task_dir)
            self.spec.task.verify(task)

        async def verify(event: TrialHookEvent) -> None:
            if event.lock.task.digest != self.spec.task.digest:
                raise ValueError("Harbor lock does not match the requested task")
            await asyncio.to_thread(verify_declaration)

        agent_error = False

        async def before_verifier(event: TrialHookEvent) -> None:
            nonlocal agent_error
            agent_error = event.result.exception_info is not None

        trial.add_hook(TrialEvent.ENVIRONMENT_START, verify)
        trial.add_hook(TrialEvent.VERIFICATION_START, before_verifier)
        try:
            with observe(trial, self.plan, self.runtimes):
                await trial.run()
        finally:
            self.result = trial.result
            # Harbor shields environment.stop(). If cancellation arrived during
            # shutdown, join the outstanding stop before a trainer can reset.
            for record in self.runtimes:
                await record.stopped.wait()
        active = asyncio.current_task()
        if active is not None and active.cancelling():
            raise asyncio.CancelledError
        return outcome(self.result, agent_error)

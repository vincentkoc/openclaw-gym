"""Immutable episode inputs. Harbor owns the task format and package digest."""

import hashlib
import json
import tarfile
from importlib.metadata import version
from pathlib import Path
from typing import Annotated, ClassVar, Literal, Self

from harbor.models.task.config import EnvironmentConfig
from harbor.models.task.task import Task
from harbor.models.task.verifier_mode import resolve_effective_verifier_env_config
from harbor.publisher.packager import Packager
from pydantic import Field, PositiveInt, field_validator, model_validator

from openclaw_gym._records import JsonRecord, Record

PRACTICE = Path(__file__).with_name("practice")
NODE_VERSION = r"^(24|26)\.[0-9]+\.[0-9]+$"
Name = Annotated[str, Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}$")]
ModelId = Annotated[str, Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._:/-]{0,255}$")]
Digest = Annotated[str, Field(pattern=r"^sha256:[0-9a-f]{64}$")]
Rate = Annotated[float, Field(ge=0, allow_inf_nan=False)]


class Package(Record):
    name: ClassVar[str] = "openclaw"
    build_record: ClassVar[str] = "package/dist/build-info.json"
    version: str = Field(pattern=r"^\d+\.\d+\.\d+(-[a-zA-Z0-9.-]+)?$")
    commit: str = Field(pattern=r"^[0-9a-f]{40}$")
    digest: Digest

    def verify(self, path: Path) -> None:
        """Inspect the two build records without extracting or executing the package."""
        with path.open("rb") as file:
            if (
                "sha256:" + hashlib.file_digest(file, "sha256").hexdigest()
                != self.digest
            ):
                raise ValueError(f"{self.name} package digest mismatch")
            file.seek(0)
            with tarfile.open(fileobj=file, mode="r:gz") as archive:
                records = []
                for name in ("package/package.json", self.build_record):
                    member = archive.getmember(name)
                    if not member.isfile() or member.size > 1024 * 1024:
                        raise ValueError(f"invalid {self.name} package metadata")
                    stream = archive.extractfile(member)
                    if stream is None:
                        raise ValueError(f"missing {self.name} package metadata")
                    record = json.load(stream)
                    if not isinstance(record, dict):
                        raise tarfile.ReadError(f"invalid {self.name} metadata object")
                    records.append(record)
        pkg, build = records
        if (
            pkg["name"] != self.name
            or pkg["version"] != self.version
            or build["version"] != self.version
            or build["commit"] != self.commit
        ):
            raise ValueError(f"{self.name} build identity mismatch")


class Exporter(Package):
    name = "@openclaw/openclaw-atif"
    build_record = "package/dist/benchmark-build.json"


REFERENCE_OPENCLAW = Package(
    version="2026.12.12",
    commit="a424da71de98ccc4e0fc38523c971a1160fbce9a",
    digest="sha256:6b219dc203757409aba79207d602c237685b747d59c1fc429d4402eb72f1ab50",
)
REFERENCE_EXPORTER = Exporter(
    version="0.1.6",
    commit="52f0726a3ae8a4e1ef35f622f7de7f1dbb6713bd",
    digest="sha256:3e08269865e21d8e77e897196893457b25217a0e40f2dba9e3c26a50eb4fe776",
)


ArtifactTransfer = Literal["safe-directory-modes-v1"]
WorkspaceTool = Literal["apply_patch", "edit", "exec", "ls", "process", "read", "write"]
EvaluationTransport = Literal["buffered-responses-to-sse", "incremental-sse"]
EvaluationMode = Literal[
    "terminal-bench-2026-12-16", "terminal-bench-task-native-2026-12-16"
]


class Evaluation(Record):
    """Include the effective exporter and transport in the normalized plan."""

    mode: EvaluationMode
    exporter: Exporter = REFERENCE_EXPORTER
    transport: EvaluationTransport = "buffered-responses-to-sse"
    baseline_comparable: Literal[False] = False

    @property
    def task_native(self) -> bool:
        return self.mode == "terminal-bench-task-native-2026-12-16"

    def resources(self, declared: "Resources") -> "Resources":
        """Keep the historical profile's override separate from task declarations."""
        if self.task_native:
            return declared
        return declared.model_copy(update={"cpus": 2.0, "memory_mb": 4096, "gpus": 0})


class Model(Record):
    provider: Name
    requested: ModelId
    resolved: ModelId | None
    thinking: Literal["off", "minimal", "low", "medium", "high", "xhigh"]
    service_tier: Literal["default", "priority", "flex"] | None
    action_format: Literal["ollama-json-v1"] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )


class Prices(Record):
    """USD per million tokens. Cached input is a subset of input."""

    input: Rate
    cached_input: Rate
    output: Rate


class Limits(Record):
    agent_sec: PositiveInt
    setup_sec: PositiveInt
    episode_sec: PositiveInt
    requests: PositiveInt
    input_tokens_per_request: PositiveInt
    output_tokens_per_request: PositiveInt
    total_tokens: PositiveInt

    @model_validator(mode="after")
    def first_request_fits(self) -> Self:
        if (
            self.input_tokens_per_request + self.output_tokens_per_request
            > self.total_tokens
        ):
            raise ValueError("total_tokens must cover one request reservation")
        return self


REFERENCE_LIMITS = Limits(
    agent_sec=900,
    setup_sec=1200,
    episode_sec=2700,
    requests=80,
    input_tokens_per_request=1_050_000,
    output_tokens_per_request=16_384,
    total_tokens=4_032_768,
)


class Resources(Record):
    cpus: float = Field(gt=0)
    memory_mb: PositiveInt
    storage_mb: PositiveInt
    gpus: int = Field(ge=0, le=0)

    @classmethod
    def declared(cls, env: EnvironmentConfig) -> Self:
        if env.tpu:
            raise ValueError("expected a CPU task")
        return cls.model_validate(
            {
                "cpus": env.cpus,
                "memory_mb": env.memory_mb,
                "storage_mb": env.storage_mb,
                "gpus": env.gpus or 0,
            }
        )


class TaskRef(Record):
    source: Literal["bundled", "local", "registry", "shellbench"]
    name: str = Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_-]*/[a-zA-Z0-9][a-zA-Z0-9_.-]*$")
    digest: Digest
    resources: Resources
    reward_key: Name

    @classmethod
    def from_local(cls, path: str | Path, *, reward_key: str = "reward") -> Self:
        """Pin the task at TASKS_DIR/ORG/NAME using Harbor's content hash."""
        task = Task(Path(path))
        digest, resources, _ = _task_details(task)
        return cls(
            name=task.name,
            source="local",
            digest=digest,
            resources=resources,
            reward_key=reward_key,
        )

    def path(self, tasks_dir: Path | None) -> Path:
        if self.source == "bundled":
            return PRACTICE
        if self.source == "shellbench" and tasks_dir is not None:
            return tasks_dir / self.name.split("/")[1]
        if self.source == "local" and tasks_dir is not None:
            return (tasks_dir / self.name).resolve()
        raise ValueError("local task requires --tasks-dir")

    def verify(self, task: Task) -> Resources | None:
        if self.source == "shellbench":
            from openclaw_gym.shellbench import verify_task

            verify_task(task, self)
            return None
        digest, resources, verifier = _task_details(task)
        if task.name != self.name or digest != self.digest:
            raise ValueError("Harbor task name or digest mismatch")
        if resources != self.resources:
            raise ValueError("Harbor task resource mismatch")
        return verifier


def _task_details(task: Task) -> tuple[str, Resources, Resources | None]:
    if task.has_steps:
        raise ValueError("expected a single-instruction Harbor task")
    digest, _ = Packager.compute_content_hash(task.task_dir)
    verifier = resolve_effective_verifier_env_config(task.config, None)
    return (
        f"sha256:{digest}",
        Resources.declared(task.config.environment),
        Resources.declared(verifier) if verifier is not None else None,
    )


class TrialSpec(Record):
    id: Name
    task: TaskRef


class Manifest(JsonRecord):
    schema_version: Literal["openclaw-gym/v1"]
    split: Literal["train", "evaluation"]
    evaluation: Evaluation | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    harbor: Literal["0.27.0"]
    artifact_transfer: ArtifactTransfer | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    openclaw: Package
    node_version: str | None = Field(
        default=None,
        pattern=NODE_VERSION,
        exclude_if=lambda value: value is None,
    )
    model: Model
    workspace_tools: tuple[WorkspaceTool, ...] | None = Field(
        default=None, min_length=1, exclude_if=lambda value: value is None
    )
    limits: Limits
    usd_per_million: Prices | None
    trials: tuple[TrialSpec, ...] = Field(min_length=1)

    @field_validator("workspace_tools")
    @classmethod
    def ordered_tools(
        cls, tools: tuple[WorkspaceTool, ...] | None
    ) -> tuple[WorkspaceTool, ...] | None:
        if tools is None:
            return None
        if len(set(tools)) != len(tools):
            raise ValueError("workspace tools must be unique")
        return tuple(sorted(tools))

    @model_validator(mode="after")
    def check_plan(self) -> Self:
        if self.model.action_format and (
            not self.workspace_tools
            or self.model.provider != "ollama"
            or self.model.resolved != self.model.requested
            or self.model.requested.lower().endswith((":cloud", "-cloud"))
            or self.model.thinking != "off"
            or self.model.service_tier is not None
        ):
            raise ValueError(
                "ollama-json-v1 requires workspace tools and a pinned local Ollama model with thinking off and no tier"
            )
        if self.evaluation:
            if self.split != "evaluation":
                raise ValueError("the Terminal-Bench mode is evaluation only")
            if (
                self.openclaw != REFERENCE_OPENCLAW
                or self.workspace_tools is not None
                or self.evaluation.exporter != REFERENCE_EXPORTER
                or self.node_version != "24.22.3"
                or self.artifact_transfer != "safe-directory-modes-v1"
                or self.model.provider != "openai"
                or self.model.thinking != "medium"
                or self.model.service_tier != "priority"
                or self.limits != REFERENCE_LIMITS
            ):
                raise ValueError(
                    "plan disagrees with the frozen Terminal-Bench profile"
                )
            for trial in self.trials:
                declared = trial.task.resources
                if declared != self.evaluation.resources(declared):
                    raise ValueError(
                        f"trial {trial.id}: the frozen profile requires the agent to "
                        "declare 2 CPUs and 4096 MiB. Keep the task unchanged and "
                        "use the task-native profile for other declarations."
                    )
        if len({trial.id for trial in self.trials}) != len(self.trials):
            raise ValueError("trial IDs must be unique")
        for trial in self.trials:
            task = trial.task
            name = task.name.lower()
            # Two public ShellBench tasks declare other Harbor namespaces.
            shellbench = (
                task.source == "shellbench"
                or name.startswith("shellbench/")
                or name
                in {
                    "parsewave/e4ecde-t2-browser-form-fix",
                    "computer-use/denver-reimbursement-pack",
                }
            )
            if shellbench and self.evaluation:
                raise ValueError("use a general evaluation plan for ShellBench")
            if self.split == "train" and (
                task.source == "registry"
                or name.startswith("terminal-bench/")
                or shellbench
            ):
                raise ValueError("benchmark tasks are evaluation only")
            if self.split == "evaluation" and (
                task.source == "bundled" or task.name == "openclaw-gym/fruit-count"
            ):
                raise ValueError("practice tasks are training only")
        return self

    @classmethod
    def practice(cls) -> Self:
        """Load the bundled training plan, even outside a source checkout."""
        return cls.load(Path(__file__).with_name("practice.json"))

    @classmethod
    def training(
        cls,
        *,
        trials: tuple[TrialSpec, ...],
        openclaw: Package,
        model: Model,
        limits: Limits,
        usd_per_million: Prices | None = None,
        node_version: str | None = None,
        artifact_transfer: ArtifactTransfer | None = None,
        workspace_tools: tuple[WorkspaceTool, ...] | None = None,
    ) -> Self:
        """Start a training plan with explicit task, build, model and budget inputs."""
        return cls(
            schema_version="openclaw-gym/v1",
            split="train",
            harbor="0.27.0",
            trials=trials,
            openclaw=openclaw,
            model=model,
            limits=limits,
            usd_per_million=usd_per_million,
            node_version=node_version,
            artifact_transfer=artifact_transfer,
            workspace_tools=workspace_tools,
        )

    @classmethod
    def terminal_bench(
        cls,
        *,
        trials: tuple[TrialSpec, ...],
        requested: str,
        resolved: str | None,
        mode: EvaluationMode,
        transport: EvaluationTransport,
        usd_per_million: Prices | None = None,
    ) -> Self:
        """Build an evaluation-only plan with the frozen runtime and policy pins."""
        return cls(
            schema_version="openclaw-gym/v1",
            split="evaluation",
            harbor="0.27.0",
            evaluation=Evaluation(mode=mode, transport=transport),
            openclaw=REFERENCE_OPENCLAW,
            node_version="24.22.3",
            artifact_transfer="safe-directory-modes-v1",
            model=Model(
                provider="openai",
                requested=requested,
                resolved=resolved,
                thinking="medium",
                service_tier="priority",
            ),
            limits=REFERENCE_LIMITS,
            usd_per_million=usd_per_million,
            trials=trials,
        )

    def with_trials(self, *trials: TrialSpec) -> Self:
        """Replace the ordered trials and recheck split, identities and limits."""
        return self.model_validate({**self.model_dump(), "trials": trials})

    def with_workspace_tools(self, *tools: WorkspaceTool) -> Self:
        """Restrict OpenClaw's native registry and pin the selection in the plan."""
        return self.model_validate({**self.model_dump(), "workspace_tools": tools})

    def trial(self, trial_id: str | None = None) -> TrialSpec:
        """Select a trial by ID. Omit the ID only for a single-trial plan."""
        if trial_id is None:
            if len(self.trials) != 1:
                raise ValueError("supply trial_id for a multi-trial plan")
            return self.trials[0]
        for spec in self.trials:
            if spec.id == trial_id:
                return spec
        raise ValueError("trial ID missing from the manifest")

    @property
    def incremental(self) -> bool:
        return (
            self.evaluation is not None
            and self.evaluation.transport == "incremental-sse"
        )

    def check_exporter(self, path: Path | None, *, required: bool) -> None:
        if self.evaluation is None:
            if path is not None:
                raise ValueError("--exporter-package requires Terminal-Bench mode")
        elif path is not None:
            self.evaluation.exporter.verify(path)
        elif required:
            raise ValueError("Terminal-Bench mode requires --exporter-package")

    @property
    def digest(self) -> str:
        payload = self.model_dump_json().encode()
        return "sha256:" + hashlib.sha256(payload).hexdigest()

    def check_runtime(self) -> None:
        if version("harbor") != self.harbor:
            raise ValueError("installed Harbor version differs from the manifest")

    def check_inputs(self, tasks_dir: Path | None = None) -> None:
        self.check_runtime()
        for trial in self.trials:
            task = trial.task
            if task.source == "registry":
                continue  # Harbor resolves the immutable ref at trial creation.
            task.verify(Task(task.path(tasks_dir)))

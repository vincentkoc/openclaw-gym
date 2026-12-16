"""Immutable episode inputs. Harbor owns the task format and package digest."""

import hashlib
import json
import tarfile
from importlib.metadata import version
from pathlib import Path
from typing import Annotated, Literal, Self

from harbor.models.task.task import Task
from harbor.publisher.packager import Packager
from pydantic import BaseModel, ConfigDict, Field, PositiveInt, model_validator

PRACTICE = Path(__file__).with_name("practice")
Name = Annotated[str, Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}$")]
ModelId = Annotated[str, Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._:/-]{0,255}$")]
Digest = Annotated[str, Field(pattern=r"^sha256:[0-9a-f]{64}$")]
Rate = Annotated[float, Field(ge=0, allow_inf_nan=False)]


class Record(BaseModel):
    model_config = ConfigDict(
        extra="forbid", frozen=True, strict=True, allow_inf_nan=False
    )


class Package(Record):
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
                raise ValueError("OpenClaw package digest mismatch")
            file.seek(0)
            with tarfile.open(fileobj=file, mode="r:gz") as archive:
                records = []
                for name in ("package/package.json", "package/dist/build-info.json"):
                    member = archive.getmember(name)
                    if not member.isfile() or member.size > 1024 * 1024:
                        raise ValueError("invalid OpenClaw package metadata")
                    stream = archive.extractfile(member)
                    if stream is None:
                        raise ValueError("missing OpenClaw package metadata")
                    record = json.load(stream)
                    if not isinstance(record, dict):
                        raise tarfile.ReadError("invalid OpenClaw metadata object")
                    records.append(record)
        pkg, build = records
        if (
            pkg["name"] != "openclaw"
            or pkg["version"] != self.version
            or build["version"] != self.version
            or build["commit"] != self.commit
        ):
            raise ValueError("OpenClaw build identity mismatch")


class Model(Record):
    provider: Name
    requested: ModelId
    resolved: ModelId | None
    thinking: Literal["off", "minimal", "low", "medium", "high", "xhigh"]
    service_tier: Literal["default", "priority", "flex"] | None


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


class Resources(Record):
    cpus: float = Field(gt=0)
    memory_mb: PositiveInt
    storage_mb: PositiveInt
    gpus: int = Field(ge=0, le=0)


class TaskRef(Record):
    source: Literal["bundled", "local", "registry"]
    name: str = Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_-]*/[a-zA-Z0-9][a-zA-Z0-9_.-]*$")
    digest: Digest
    resources: Resources
    reward_key: Name

    def verify(self, task: Task) -> None:
        digest, _ = Packager.compute_content_hash(task.task_dir)
        if task.name != self.name or f"sha256:{digest}" != self.digest:
            raise ValueError("Harbor task name or digest mismatch")
        if task.has_steps:
            raise ValueError("expected a single-instruction Harbor task")
        env = task.config.environment
        if (env.cpus, env.memory_mb, env.storage_mb, env.gpus or 0) != (
            self.resources.cpus,
            self.resources.memory_mb,
            self.resources.storage_mb,
            0,
        ) or env.tpu is not None:
            raise ValueError("Harbor task resource mismatch")


class TrialSpec(Record):
    id: Name
    task: TaskRef


class Manifest(Record):
    schema_version: Literal["openclaw-gym/v1"]
    split: Literal["train", "evaluation"]
    harbor: Literal["0.27.0"]
    openclaw: Package
    model: Model
    limits: Limits
    usd_per_million: Prices | None
    trials: tuple[TrialSpec, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def check_plan(self) -> Self:
        if len({trial.id for trial in self.trials}) != len(self.trials):
            raise ValueError("trial IDs must be unique")
        for trial in self.trials:
            task = trial.task
            if self.split == "train" and (
                task.source == "registry"
                or task.name.lower().startswith("terminal-bench/")
            ):
                raise ValueError("benchmark tasks are evaluation only")
            if self.split == "evaluation" and (
                task.source == "bundled" or task.name == "openclaw-gym/fruit-count"
            ):
                raise ValueError("practice tasks are training only")
        return self

    @property
    def digest(self) -> str:
        payload = self.model_dump_json().encode()
        return "sha256:" + hashlib.sha256(payload).hexdigest()

    def check_inputs(self, tasks_dir: Path | None = None) -> None:
        if version("harbor") != self.harbor:
            raise ValueError("installed Harbor version differs from the manifest")
        for trial in self.trials:
            task = trial.task
            if task.source == "registry":
                continue  # Harbor resolves the immutable ref at trial creation.
            if task.source == "local":
                if tasks_dir is None:
                    raise ValueError("local task requires --tasks-dir")
                path = tasks_dir / task.name
            else:
                path = PRACTICE
            task.verify(Task(path))

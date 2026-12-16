"""Private episode snapshots and deterministic, offline transition replay."""

import json
import os
from collections.abc import Iterator
from copy import deepcopy
from itertools import chain
from pathlib import Path
from typing import Any, Literal, Self
from uuid import UUID

from pydantic import AwareDatetime, Field, NonNegativeInt, model_validator

from openclaw_gym.accounting import Turn, accounting, response_charge
from openclaw_gym.episode import (
    Episode,
    Frame,
    Outcome,
    prepare_request,
)
from openclaw_gym.gateway import stream_receipt
from openclaw_gym.manifest import Digest, Manifest, Name, Record, Resources, TrialSpec
from openclaw_gym.timing import Evidence, ExportStatus, family_events, read_events


def _create(path: Path):
    return os.fdopen(
        os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600),
        "w",
        encoding="utf-8",
    )


class Environment(Record):
    project: Name
    resources: Resources
    container_id: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    image_id: Digest | None
    containers_removed: bool | None
    project_removed: bool | None = None


class Trace(Record):
    schema_version: Literal["openclaw-gym/trace-v1"]
    manifest: Manifest
    manifest_digest: Digest
    trial_id: Name
    attempt: Name
    harbor_trial_id: UUID | None = None
    harness: Literal["openclaw"] = "openclaw"
    agent_metadata: dict[str, Any] | None = None
    environments: tuple[Environment, ...] = ()
    started_at: AwareDatetime | None = None
    phase_ms: dict[
        Literal["environment_setup", "agent_setup", "agent_execution", "verifier"],
        NonNegativeInt,
    ]
    elapsed_ms: NonNegativeInt
    native: Evidence | None = None
    family_export: ExportStatus | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    turns: tuple[Turn, ...]
    outcome: Outcome

    @property
    def spec(self) -> TrialSpec:
        for spec in self.manifest.trials:
            if spec.id == self.trial_id:
                return spec
        raise ValueError("trial ID missing from the manifest")

    @model_validator(mode="after")
    def check_trace(self) -> Self:
        if self.manifest.digest != self.manifest_digest:
            raise ValueError("trace manifest digest mismatch")
        if self.manifest.evaluation:
            if not self.family_export or (self.family_export == "complete") != (
                self.native is not None
            ):
                raise ValueError("inconsistent family export evidence")
        elif self.family_export:
            raise ValueError("family export requires Terminal-Bench mode")
        graded = self.outcome.status == "graded"
        reward_key = self.spec.task.reward_key
        if graded and (
            not self.turns or reward_key not in (self.outcome.rewards or {})
        ):
            raise ValueError("graded episode missing decisions or selected reward")
        previous = charged = 0
        response_ids = set()
        for i, turn in enumerate(self.turns):
            if prepare_request(self.manifest, turn.request, i, charged) != turn.request:
                raise ValueError("request disagrees with manifest or budget")
            if not previous <= turn.requested_ms <= self.elapsed_ms:
                raise ValueError("invalid request timing")
            if turn.response is None:
                if graded or i + 1 != len(self.turns) or turn.answered_ms is not None:
                    raise ValueError("only a truncated final request may be unanswered")
            else:
                if (
                    turn.answered_ms is None
                    or not turn.requested_ms <= turn.answered_ms <= self.elapsed_ms
                ):
                    raise ValueError("invalid response timing")
                previous = turn.answered_ms
                if self.manifest.incremental:
                    key = stream_receipt(turn.response)["id"]
                    if key in response_ids:
                        raise ValueError("duplicate streamed response ID")
                    response_ids.add(key)
                charge = response_charge(self.manifest, turn)
                if isinstance(charge, str):
                    if (
                        self.manifest.incremental
                        or i + 1 != len(self.turns)
                        or self.outcome.status != charge
                    ):
                        raise ValueError("response disagrees with episode outcome")
                else:
                    charged += charge
        return self

    @classmethod
    def capture(cls, env: Episode) -> Self:
        """Call after a Harbor episode closes and before its next reset."""
        from openclaw_gym.harbor import HarborDriver

        driver = env.driver
        if not isinstance(driver, HarborDriver) or (env.plan, env.trial) != (
            driver.plan,
            driver.spec,
        ):
            raise ValueError("expected the matching Harbor driver")
        if env.outcome is None:
            raise ValueError("episode has not finished")
        result = driver.result
        phases = {}
        if result:
            for name in (
                "environment_setup",
                "agent_setup",
                "agent_execution",
                "verifier",
            ):
                timing = getattr(result, name)
                if timing and timing.started_at and timing.finished_at:
                    seconds = (timing.finished_at - timing.started_at).total_seconds()
                    if seconds >= 0:
                        phases[name] = round(seconds * 1000)
        metadata = (
            result.agent_result.metadata if result and result.agent_result else None
        )
        export_status = None
        if env.plan.evaluation:
            export_status, native = family_events(driver.agent_logs, metadata)
        else:
            events = driver.private / "events.jsonl"
            native = read_events(events) if events.is_file() else None
        return cls(
            schema_version="openclaw-gym/trace-v1",
            manifest=env.plan,
            manifest_digest=env.plan.digest,
            trial_id=env.trial.id,
            attempt=driver.private.name,
            harbor_trial_id=result.id if result else None,
            agent_metadata=metadata,
            environments=tuple(
                Environment.model_validate(item, from_attributes=True)
                for item in driver.runtimes
            ),
            started_at=result.started_at if result else None,
            phase_ms=phases,
            elapsed_ms=env.elapsed_ms,
            native=native,
            family_export=export_status,
            turns=tuple(env.turns),
            outcome=env.outcome,
        )

    @classmethod
    def load(cls, path: Path) -> Self:
        return cls.model_validate_json(path.read_bytes())

    def save(self, path: Path) -> None:
        with _create(path) as file:
            file.write(self.model_dump_json() + "\n")

    def replay(self) -> Iterator[Frame]:
        for turn in self.turns:
            yield Frame(deepcopy(turn.request), 0.0, False, False, None)
        yield self.outcome.frame(self.spec.task.reward_key)

    def summary(self) -> dict[str, Any]:
        """Only allowlisted identifiers, measurements and status reach stdout."""
        end = self.outcome.frame(self.spec.task.reward_key)
        summary = {
            "manifest": self.manifest_digest,
            "trial": self.trial_id,
            "attempt": self.attempt,
            "status": self.outcome.status,
            "reward": end.reward,
            "terminated": end.terminated,
            "truncated": end.truncated,
            "elapsed_ms": self.elapsed_ms,
            "phase_ms": self.phase_ms.copy(),
            "environments": [
                {
                    "image_id": e.image_id,
                    "containers_removed": e.containers_removed,
                    "project_removed": e.project_removed,
                }
                for e in self.environments
            ],
            "native": self.native.summary(self.turns) if self.native else None,
            "accounting": accounting(self.manifest, self.turns),
        }
        if self.manifest.evaluation:
            summary.update(
                evaluation=self.manifest.evaluation.model_dump(),
                family_export=self.family_export,
                fast_served=bool(self.turns)
                and all(
                    (t.response or {}).get("service_tier") == "fast" for t in self.turns
                ),
            )
        return summary

    def transitions(self) -> Iterator[dict[str, Any]]:
        """One row per submitted response, including an interrupted final transition."""
        if self.manifest.split != "train":
            raise ValueError("evaluation episodes cannot be exported for training")
        spec = self.spec
        end = self.outcome.frame(spec.task.reward_key)
        for i, turn in enumerate(self.turns):
            if turn.response is None or turn.answered_ms is None:
                break
            next_turn = self.turns[i + 1] if i + 1 < len(self.turns) else None
            last = next_turn is None or next_turn.response is None
            row = {
                "schema_version": "openclaw-gym/transition-v1",
                "manifest": self.manifest_digest,
                "trial": self.trial_id,
                "attempt": self.attempt,
                "step": i,
                "task": spec.task.digest,
                "observation": deepcopy(turn.request),
                "action": deepcopy(turn.response),
                "next_observation": deepcopy(next_turn.request) if next_turn else None,
                "reward": end.reward if last else 0.0,
                "terminated": last and end.terminated,
                "truncated": last and end.truncated,
                "requested_ms": turn.requested_ms,
                "answered_ms": turn.answered_ms,
                "usage": turn.usage.model_dump(),
            }
            if last:
                row["episode"] = {
                    "harness": self.harness,
                    "harbor": self.manifest.harbor,
                    "package": self.manifest.openclaw.model_dump(),
                    "model": self.manifest.model.model_dump(),
                    "outcome": self.outcome.model_dump(),
                    "summary": self.summary(),
                    "tools": [
                        tool.model_dump(mode="json") for tool in self.native.tools
                    ]
                    if self.native
                    else None,
                }
            yield row

    def export(self, path: Path) -> int:
        rows = self.transitions()
        first = next(rows, None)
        if first is None:
            raise ValueError("episode has no submitted responses")
        count = 0
        with _create(path) as file:
            for row in chain((first,), rows):
                file.write(json.dumps(row, allow_nan=False) + "\n")
                count += 1
        return count

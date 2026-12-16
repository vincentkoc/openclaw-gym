"""Run two serial, evaluation-only Harbor trials with a loopback Responses fixture."""

import argparse
import json
import os
import shutil
from contextlib import redirect_stdout
from pathlib import Path
from secrets import token_hex
from typing import get_args

from harbor.models.task.task import Task
from harbor.publisher.packager import Packager

from openclaw_gym import cli
from openclaw_gym._parity_server import MODEL, serve
from openclaw_gym.episode import Payload
from openclaw_gym.manifest import (
    REFERENCE_EXPORTER,
    REFERENCE_LIMITS,
    REFERENCE_OPENCLAW,
    Evaluation,
    EvaluationMode,
    Manifest,
    Model,
    Resources,
    TaskRef,
    TrialSpec,
)
from openclaw_gym.trace import Trace

TASK = "openclaw-gym/native-parity"


def make_task(root: Path) -> tuple[TaskRef, str]:
    task = shutil.copytree(Path(__file__).with_name("native_task"), root / TASK)
    challenge = token_hex(16)
    (task / "environment/challenge.txt").write_text(challenge + "\n")
    (task / "tests").chmod(0o755)
    (task / "tests/test.sh").chmod(0o755)
    digest, _ = Packager.compute_content_hash(task)
    return TaskRef(
        source="local",
        name=TASK,
        digest="sha256:" + digest,
        reward_key="reward",
        resources=Resources(cpus=2, memory_mb=4096, storage_mb=10240, gpus=0),
    ), challenge


def make_plan(
    task: TaskRef,
    name: str,
    *,
    mode: EvaluationMode = "terminal-bench-2026-12-16",
) -> Manifest:
    return Manifest(
        schema_version="openclaw-gym/v1",
        split="evaluation",
        harbor="0.27.0",
        evaluation=Evaluation(mode=mode, transport="incremental-sse"),
        openclaw=REFERENCE_OPENCLAW,
        node_version="24.22.3",
        artifact_transfer="safe-directory-modes-v1",
        model=Model(
            provider="openai",
            requested=MODEL,
            resolved=MODEL,
            thinking="medium",
            service_tier="priority",
        ),
        limits=REFERENCE_LIMITS,
        usd_per_million=None,
        trials=(TrialSpec(id=name, task=task),),
    )


def _check_projects(
    trace: Trace, plan: Manifest, output: Path, verifier_resources: Resources
) -> None:
    if (
        plan.evaluation is None
        or trace.manifest != plan
        or not trace.harbor_trial_id
        or len(trace.environments) != 2
    ):
        raise ValueError("missing the expected Harbor trial and separate verifier")
    agent, verifier = trace.environments
    expected = (
        plan.evaluation.resources(trace.spec.task.resources),
        plan.evaluation.resources(verifier_resources),
    )
    if (
        agent.project != f"{trace.attempt}__env"
        or verifier.project != f"{trace.attempt}__verifier__trial"
        or agent.container_id == verifier.container_id
        or not all(
            e.resources == resources
            and e.container_id
            and e.image_id
            and e.containers_removed
            and e.project_removed
            for e, resources in zip(trace.environments, expected, strict=True)
        )
        or any(output.rglob(".verifier-artifacts-*"))
    ):
        raise ValueError("missing runtime identity, limits or exact project cleanup")


def _check_outcome(trace: Trace, truncated: bool, code: int) -> None:
    summary = trace.summary()
    counts = summary["accounting"]
    if truncated:
        limits = trace.manifest.limits
        reservation = limits.input_tokens_per_request + limits.output_tokens_per_request
        if (
            code != 1
            or trace.outcome.status != "policy_failed"
            or trace.outcome.error_type != "UncertainResponse"
            or summary["reward"] is not None
            or not summary["truncated"]
            or counts["responses"] != 0
            or counts["held_requests"] != 1
            or counts["held_tokens"] != reservation
        ):
            raise ValueError("expected a failed policy and one full held reservation")
        return
    native = trace.native
    if (
        code != 0
        or summary["reward"] != 1
        or not summary["terminated"]
        or counts["held_requests"]
        or counts["responses"] != 3
        or trace.family_export != "complete"
        or native is None
        or not summary["native"]["response_ids_match"]
        or native.malformed
        or native.duplicates
        or native.unmatched_results
        or [tool.name for tool in native.tools] != ["read", "write"]
        or not all(tool.success and tool.returned_at for tool in native.tools)
    ):
        raise ValueError(
            "expected a graded read/write roundtrip with complete ATIF evidence"
        )


def run_case(
    args: argparse.Namespace, task: TaskRef, challenge: str, *, truncated: bool
) -> Payload:
    name = "truncated" if truncated else "roundtrip"
    plan = make_plan(task, name, mode=args.mode)
    verifier_resources = task.verify(Task(task.path(args.output)))
    if verifier_resources is None:
        raise ValueError("native fixture requires a separate verifier")
    manifest = args.output / f"{name}.json"
    manifest.write_text(plan.model_dump_json(indent=2) + "\n")
    output = args.output / name
    with (
        serve(challenge, truncated) as server,
        (args.output / f"{name}.jsonl").open("x") as log,
        redirect_stdout(log),
    ):
        code = cli._dispatch(
            argparse.Namespace(
                command="run",
                manifest=manifest,
                package=args.package,
                exporter_package=args.exporter_package,
                tasks_dir=args.output,
                gateway=server.url,
                output=output,
            )
        )
    trace = Trace.load(output / "0001.json")
    _check_projects(trace, plan, output, verifier_resources)
    transport = server.evidence(trace)
    _check_outcome(trace, truncated, code)
    meta = trace.agent_metadata or {}
    runtime = meta.get("runtime", {})
    if (
        meta.get("uid") != 1000
        or meta.get("gid") != 1000
        or meta.get("workspace_writable") is not True
        or runtime.get("node") != plan.node_version
        or runtime.get("npm") != "11.19.1"
    ):
        raise ValueError(f"{name} did not use the pinned Node/npm and task user")
    if not truncated and (
        runtime["commit"] != REFERENCE_OPENCLAW.commit
        or runtime["version"] != REFERENCE_OPENCLAW.version
        or runtime["jobAccess"] != {"uid": 1000, "gid": 1000, "mode": 0o600}
        or runtime["requests"] != 3
        or not runtime["agentOk"]
    ):
        raise ValueError("unexpected native OpenClaw identity or invocation")
    summary = trace.summary()
    return {
        "trial_id": str(trace.harbor_trial_id),
        "attempt": trace.attempt,
        "manifest": plan.digest,
        "reward": summary["reward"],
        "status": trace.outcome.status,
        "error_type": trace.outcome.error_type,
        "runtime": runtime,
        "uid": meta["uid"],
        "gid": meta["gid"],
        "workspace_writable": meta["workspace_writable"],
        "family_export": trace.family_export,
        "native": summary["native"],
        "environments": [e.model_dump() for e in trace.environments],
        "accounting": summary["accounting"],
        **transport,
    }


def run(args: argparse.Namespace) -> None:
    if os.environ.get("OPENAI_API_KEY") or any(
        k.startswith("OPENCLAW_GYM_TOKEN_") for k in os.environ
    ):
        raise ValueError(
            "run this loopback fixture without provider or gym credentials"
        )
    REFERENCE_OPENCLAW.verify(args.package)
    REFERENCE_EXPORTER.verify(args.exporter_package)
    args.output.mkdir(mode=0o700, parents=True)
    task, challenge = make_task(args.output)
    # Do not start the failure probe while the first trial is unverified.
    success = run_case(args, task, challenge, truncated=False)
    failure = run_case(args, task, challenge, truncated=True)
    receipt = {
        "schema": "openclaw-gym/native-fixture-v1",
        "baseline_comparable": False,
        "split": "evaluation",
        "simulated_responses": True,
        "harbor": "0.27.0",
        "task_digest": task.digest,
        "evaluation_mode": args.mode,
        "transport": "incremental-sse",
        "openclaw": REFERENCE_OPENCLAW.model_dump(),
        "exporter": REFERENCE_EXPORTER.model_dump(),
        "roundtrip": success,
        "truncated": failure,
    }
    with (args.output / "receipt.json").open("x") as file:
        json.dump({**receipt, "fixture_passed": True}, file, indent=2)
        file.write("\n")
    print("Native fixture passed. Responses simulated. baseline_comparable=false")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--package", required=True, type=Path, help="original OpenClaw tarball"
    )
    parser.add_argument(
        "--exporter-package",
        required=True,
        type=Path,
        help="original family exporter tarball",
    )
    parser.add_argument(
        "--output", required=True, type=Path, help="fresh private directory"
    )
    parser.add_argument(
        "--mode",
        choices=get_args(EvaluationMode),
        default="terminal-bench-2026-12-16",
        help="resource profile to qualify; the historical profile remains the default",
    )
    args = parser.parse_args()
    os.umask(0o077)
    run(args)


if __name__ == "__main__":
    main()

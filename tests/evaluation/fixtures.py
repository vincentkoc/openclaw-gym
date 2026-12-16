"""Independent manifests, CLI stubs and event bytes for offline checks."""

import json
import shutil
from pathlib import Path

from openclaw_gym.manifest import Manifest

MODE = "terminal-bench-2026-12-16"
TASK_NATIVE_MODE = "terminal-bench-task-native-2026-12-16"


def evaluation():
    return {
        "schema_version": "openclaw-gym/v1",
        "split": "evaluation",
        "evaluation": {"mode": MODE},
        "harbor": "0.27.0",
        "openclaw": {
            "version": "2026.12.12",
            "commit": "a424da71de98ccc4e0fc38523c971a1160fbce9a",
            "digest": "sha256:6b219dc203757409aba79207d602c237685b747d59c1fc429d4402eb72f1ab50",
        },
        "node_version": "24.22.3",
        "artifact_transfer": "safe-directory-modes-v1",
        "model": {
            "provider": "openai",
            "requested": "test-model",
            "resolved": None,
            "thinking": "medium",
            "service_tier": "priority",
        },
        "limits": {
            "agent_sec": 900,
            "setup_sec": 1200,
            "episode_sec": 2700,
            "requests": 80,
            "input_tokens_per_request": 1050000,
            "output_tokens_per_request": 16384,
            "total_tokens": 4032768,
        },
        "usd_per_million": None,
        "trials": [
            {
                "id": "test",
                "task": {
                    "source": "registry",
                    "name": "example/synthetic",
                    "digest": "sha256:" + "0" * 64,
                    "resources": {
                        "cpus": 2,
                        "memory_mb": 4096,
                        "storage_mb": 10240,
                        "gpus": 0,
                    },
                    "reward_key": "reward",
                },
            }
        ],
    }


def parse(data):
    return Manifest.model_validate_json(json.dumps(data))


def install_synthetic_clis(tmp_path, job, status):
    package = tmp_path / "openclaw"
    exporter = tmp_path / "@openclaw/openclaw-atif"
    for path, name, pin, build, bin_name in (
        (package, "openclaw", job["package"], "build-info.json", "openclaw"),
        (
            exporter,
            "@openclaw/openclaw-atif",
            job.get("evaluation", {}).get("exporter"),
            "benchmark-build.json",
            "openclaw-atif",
        ),
    ):
        if pin is None:
            continue
        (path / "dist").mkdir(parents=True)
        metadata = {
            "name": name,
            "type": "module",
            "version": pin["version"],
            "bin": {bin_name: "dist/cli-main.js"},
        }
        (path / "package.json").write_text(json.dumps(metadata))
        record = {"version": pin["version"], "commit": pin["commit"]}
        if status == "wrong-build" and path == exporter:
            record["commit"] = "f" * 40
        (path / "dist" / build).write_text(json.dumps(record))
        shutil.copyfile(Path(__file__).with_name("cli.mjs"), path / "dist/cli-main.js")
    return package


def terminal(i, **changes):
    response = {
        "status": "completed",
        "id": f"resp_{i}",
        "model": "snapshot",
        "usage": {"input_tokens": 3, "output_tokens": 7, "total_tokens": 10},
        "output": [],
        "service_tier": "fast",
        **changes,
    }
    data = json.dumps({"type": "response.completed", "response": response})
    return f"event: response.completed\r\ndata: {data}\r\n\r\ndata: [DONE]\n\n".encode()


def delta(i):
    return (
        f": turn {i}\r\n\r\n"
        "id: 0\r\nevent: response.output_text.delta\r\n"
        'data: {"type":"response.output_text.delta",\r\ndata: "delta":"🦊東京"}\r\n\r\n'
    ).encode()


def prefix(i):
    return (
        delta(i)
        + (
            'data: {"type":"response.function_call_arguments.delta","delta":"{"}\n\n'
            'data: {"type":"response.custom_tool_call_input.delta","delta":"λ"}\n\n'
            'data: {"type":"response.reasoning_summary_text.delta","delta":"…"}\n\n'
        ).encode()
    )

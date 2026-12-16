"""Opt-in local HTTP policy with a synthetic Harbor task and separate verifier."""

import argparse
import json
import shutil
import subprocess
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread

from harbor.publisher.packager import Packager

from openclaw_gym.manifest import PRACTICE
from openclaw_gym.policy import as_stream, practice
from openclaw_gym.trace import Trace


class Trainer(BaseHTTPRequestHandler):
    def do_POST(self):
        assert self.path == "/v1/responses"
        data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        assert data["stream"] and not data["store"]
        assert data["reasoning"]["effort"] == "medium"
        # Simulated counts exercise the required terminal gateway receipt.
        reply = as_stream(
            dict(
                practice(data),
                service_tier="default",
                usage={
                    "input_tokens": 100,
                    "output_tokens": 20,
                    "input_tokens_details": {"cached_tokens": 0},
                },
            )
        )
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(reply)))
        self.end_headers()
        self.wfile.write(reply)


def smoke(package: Path, root: Path, node_version: str | None = None):
    data = json.loads(Path("examples/practice.json").read_text())
    data["node_version"] = node_version
    data["artifact_transfer"] = "safe-directory-modes-v1"
    data["model"].update(provider="local", resolved=None, thinking="medium")
    task = data["trials"][0]["task"]
    local = shutil.copytree(PRACTICE, root / task["name"])
    # Model a checkout created under umask 077. The task image must make
    # its input readable to the effective user regardless of checkout mode.
    (local / "environment/fruit.txt").chmod(0o600)
    # Keep the grader bytes and scoring identical. A separate non-root
    # verifier must traverse the re-staged out/ directory to read the answer.
    (local / "tests/test.sh").chmod(0o755)
    config = local / "task.toml"
    config.write_text(
        'artifacts = ["/app"]\n'
        + config.read_text()
        .replace('user = "root"', 'user = "node"')
        .replace("[verifier]", '[verifier]\nenvironment_mode = "separate"')
        + "\n[verifier.environment]\ncpus = 1\nmemory_mb = 4096\nstorage_mb = 10240\ngpus = 0\n"
    )
    digest, _ = Packager.compute_content_hash(local)
    task.update(source="local", digest=f"sha256:{digest}")
    plan = root / "plan.json"
    plan.write_text(json.dumps(data))
    with HTTPServer(("127.0.0.1", 0), Trainer) as server:
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            subprocess.run(
                [
                    "openclaw-gym",
                    "run",
                    plan,
                    "--package",
                    package,
                    "--tasks-dir",
                    root,
                    "--gateway",
                    f"http://127.0.0.1:{server.server_port}/v1/responses",
                    "--output",
                    root / "run",
                ],
                check=True,
            )
        finally:
            server.shutdown()
            thread.join()

    trace = Trace.load(root / "run/0001.json")
    agent, verifier = trace.environments
    assert [agent.resources.cpus, verifier.resources.cpus] == [2, 1]
    assert agent.project != verifier.project
    assert agent.container_id != verifier.container_id
    assert all(
        e.container_id and e.image_id and e.containers_removed and e.project_removed
        for e in trace.environments
    )
    assert trace.native and trace.native.summary(trace.turns)["response_ids_match"]
    assert all(tool.success for tool in trace.native.tools)
    assert trace.summary()["accounting"]["held_requests"] == 0
    assert trace.agent_metadata and trace.agent_metadata["uid"] == 1000
    assert not trace.agent_metadata["workspace_writable"]
    runtime = trace.agent_metadata["runtime"]
    assert trace.agent_metadata["gid"] == 1000
    assert runtime["jobAccess"] == {"uid": 1000, "gid": 1000, "mode": 0o600}
    assert runtime["npm"] and runtime["node"]
    if node_version:
        assert runtime["node"] == node_version
    trial = root / "run" / trace.attempt
    harbor = json.loads((trial / "harbor" / trace.attempt / "result.json").read_bytes())
    context = harbor["agent_result"]
    assert context["n_input_tokens"] == 300
    assert context["n_cache_tokens"] == 0
    assert context["n_output_tokens"] == 60
    assert context["cost_usd"] is None
    assert not list((root / "run").rglob(".verifier-artifacts-*"))
    assert trace.outcome.status == "graded" and trace.outcome.rewards == {"reward": 1.0}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("--node-version")
    args = parser.parse_args()
    with TemporaryDirectory() as directory:
        smoke(args.package, Path(directory), args.node_version)

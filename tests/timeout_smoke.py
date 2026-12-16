"""Opt-in test of a stalled policy under a real Harbor deadline or SIGTERM."""

import json
import subprocess
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread

from openclaw_gym.trace import Trace


def smoke(package: Path, root: Path, *, interrupt: bool):
    data = json.loads(Path("examples/practice.json").read_text())
    data["model"].update(provider="local", resolved=None)
    data["limits"]["agent_sec"] = 40
    data["trials"].append(dict(data["trials"][0], id="must-not-start"))
    plan = root / "plan.json"
    plan.write_text(json.dumps(data))
    run = root / "run"
    requests = []
    disconnected = []

    class Pending(BaseHTTPRequestHandler):
        def do_POST(self):
            self.connection.settimeout(90)
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append(body["max_output_tokens"])
            if interrupt:
                runner.terminate()  # Only the CLI child created by this smoke.
            # Never reply. The policy must close this connection during teardown.
            disconnected.append(self.rfile.read(1) == b"")

    with (
        HTTPServer(("127.0.0.1", 0), Pending) as server,
        subprocess.Popen(
            [
                "openclaw-gym",
                "run",
                plan,
                "--package",
                package,
                "--gateway",
                f"http://127.0.0.1:{server.server_port}/v1/responses",
                "--output",
                run,
            ]
        ) as runner,
    ):
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            code = runner.wait()
        finally:
            server.shutdown()
            thread.join()

    trace = Trace.load(run / "0001.json")
    assert code == (143 if interrupt else 1)
    assert trace.outcome.status == ("cancelled" if interrupt else "timeout")
    assert requests == [4096] and disconnected == [True]
    assert len(trace.turns) == 1 and trace.turns[0].response is None
    assert trace.summary()["accounting"]["held_tokens"] == 69632
    assert not (run / "0002.json").exists()
    (record,) = trace.environments
    assert record.container_id and record.image_id
    assert record.project == f"{trace.attempt}__env"
    assert record.project_removed and record.containers_removed
    label = f"label=com.docker.compose.project={record.project}"
    for resource, flags in (("container", "-aq"), ("network", "-q"), ("volume", "-q")):
        assert not subprocess.check_output(
            ["docker", resource, "ls", flags, "--filter", label]
        ).strip()


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        smoke(Path(sys.argv[1]), Path(directory), interrupt="--interrupt" in sys.argv)

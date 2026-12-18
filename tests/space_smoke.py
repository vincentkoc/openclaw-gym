"""Exercise a local practice image on a disposable Docker worker."""

import hashlib
import json
import subprocess
import sys
import time
from contextlib import contextmanager
from http.client import HTTPException
from pathlib import Path
from urllib.request import urlopen

from openenv import GenericEnvClient


def docker(*args):
    return subprocess.check_output(["docker", *args], text=True, timeout=60).strip()


def inspect(container):
    (record,) = json.loads(docker("inspect", container))
    assert record["Id"] == container
    return record


@contextmanager
def worker(image, *, user=None):
    container = docker(
        "create",
        "--init",
        "--cpus=2",
        "--memory=4g",
        "--read-only",
        *(["--user", user] if user else []),
        "--tmpfs",
        "/tmp:rw,nosuid,nodev,mode=1777",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "-p",
        "127.0.0.1::8000",
        image,
    )
    try:
        docker("start", container)
        record = inspect(container)
        limits = record["HostConfig"]
        assert limits["NanoCpus"] == 2_000_000_000 and limits["Memory"] == 4096 << 20
        assert limits["ReadonlyRootfs"]
        assert record["Config"]["User"] == (user or "1000:1000")
        labels = record["Config"]["Labels"]
        assert labels["org.opencontainers.image.licenses"] == "MIT"
        for field in ("title", "description", "source", "version"):
            assert labels[f"org.opencontainers.image.{field}"]
        assert not (limits["Privileged"] or limits["Devices"] or limits["PidMode"])
        assert all(m["Type"] == "tmpfs" for m in record["Mounts"])
        (binding,) = record["NetworkSettings"]["Ports"]["8000/tcp"]
        assert binding["HostIp"] == "127.0.0.1"
        url = f"http://127.0.0.1:{binding['HostPort']}"
        deadline = time.monotonic() + 90
        while True:
            try:
                with urlopen(url + "/health", timeout=2) as response:
                    assert response.status == 200
                    break
            except (OSError, HTTPException):
                if (
                    not inspect(container)["State"]["Running"]
                    or time.monotonic() >= deadline
                ):
                    raise RuntimeError("Space failed to start") from None
                time.sleep(0.5)
        yield container, url
    finally:
        if inspect(container)["State"]["Running"]:
            docker("stop", "--time", "15", container)
        assert docker("rm", container) == container
        assert not docker("container", "ls", "-aq", "--filter", f"id={container}")
        print("verified exact container removal", flush=True)


def check_cleanup(container):
    deadline = time.monotonic() + 15
    while True:
        probe = docker(
            "exec",
            container,
            "python",
            "-c",
            """
from pathlib import Path
root = Path('/tmp')
active = (root / 'openclaw-practice').is_symlink() or any(root.glob('episode-*'))
node = any(p.resolve().name == 'node' for p in Path('/proc').glob('[0-9]*/exe'))
print('pending' if active or node else 'clear')
""",
        )
        if probe == "clear":
            return
        if time.monotonic() >= deadline:
            raise RuntimeError("Space left a child process or private session")
        time.sleep(0.2)


def check_installation(container, space):
    pins = dict(
        line.split("==")
        for line in (space / "requirements.txt").read_text().splitlines()
    )
    # Check installed files, not the build context retained under /opt/gym.
    files = {
        p.relative_to(space).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for directory in ("openclaw_gym", "server")
        for p in (space / directory).rglob("*")
        if p.is_file() and "__pycache__" not in p.parts
    }
    actual = docker(
        "exec",
        container,
        "python",
        "-c",
        """
import hashlib, json, sys
from importlib.metadata import distribution, version
from pathlib import Path
from sysconfig import get_path
site = Path(get_path('purelib'))
paths = json.loads(sys.argv[2])
package = distribution("openclaw-gym-practice")
print(json.dumps({
    "license": package.metadata["License-Expression"],
    "notice": package.read_text("licenses/LICENSE"),
    "pins": {name: version(name) for name in json.loads(sys.argv[1])},
    "files": {p: hashlib.sha256(
        ((site / 'openclaw_practice' if p.startswith('server/') else site) / p).read_bytes()
    ).hexdigest() for p in paths},
    "openclaw": json.loads(Path('/opt/native/node_modules/openclaw/package.json').read_text())['version'],
}))
""",
        json.dumps(list(pins)),
        json.dumps(list(files)),
    )
    plan = json.loads((space / "openclaw_gym/practice.json").read_text())
    assert json.loads(actual) == {
        "license": "MIT",
        "notice": (space / "LICENSE").read_text(),
        "pins": pins,
        "files": files,
        "openclaw": plan["openclaw"]["version"],
    }
    print(
        f"verified OpenClaw, {len(pins)} Python pins and {len(files)} installed files",
        flush=True,
    )


def run(image, space):
    with worker(image) as (container, url):
        check_installation(container, space)
        with GenericEnvClient(base_url=url, message_timeout_s=180) as client:
            first = client.reset()
            assert not first.done and first.observation["next_operation"] == "read", (
                first.observation["status"]
            )
            assert (
                client.step({"operation": "read"}).observation["next_operation"]
                == "write"
            )
            written = client.step({"operation": "write", "count": 0})
            assert written.observation["next_operation"] == "finish"
            assert written.observation["result"] is None
            assert docker("exec", container, "cat", "/app/out/count.txt") == "0"
            frame = client.step({"operation": "finish"})
            assert (
                frame.done
                and frame.reward == 0
                and frame.observation["status"] == "graded"
            )
            check_cleanup(container)
            print("verified wrong answer and reward 0", flush=True)
            assert not client.reset().done
            assert (
                docker("exec", container, "test", "!", "-e", "/app/out/count.txt") == ""
            )
        check_cleanup(container)
        print("verified reset and disconnect cleanup", flush=True)
        result = subprocess.run(
            [sys.executable, space / "client.py", "--port", url.rsplit(":", 1)[1]],
            check=True,
            stdout=subprocess.PIPE,
            text=True,
            timeout=180,
        )
        assert result.stdout.strip() == "reward 1.0"
        check_cleanup(container)
        print("verified packaged client and reward 1", flush=True)

    # OpenEnv's Docker validator overrides USER. A passing startup probe alone
    # does not prove this user can launch OpenClaw and reach the grader.
    with worker(image, user="65532:65532") as (container, url):
        report = subprocess.check_output(
            ["openclaw-gym", "hf", "play", "--port", url.rsplit(":", 1)[1]],
            text=True,
            timeout=180,
        )
        assert json.loads(report) == {"status": "graded", "reward": 1.0}
        check_cleanup(container)
        print("verified validator UID and CLI reward 1", flush=True)


if __name__ == "__main__":
    run(sys.argv[1], Path(sys.argv[2]))

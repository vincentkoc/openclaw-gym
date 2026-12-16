"""Run the documented examples without allocating a container or calling a model."""

import asyncio
import runpy
import shutil
import socket
import subprocess
import sys
from pathlib import Path

import pytest

import openclaw_gym as gym
from openclaw_gym.harbor import HarborDriver

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def test_offline_example_from_an_empty_directory(tmp_path):
    result = subprocess.run(
        [sys.executable, EXAMPLES / "offline.py"],
        cwd=tmp_path,
        text=True,
        capture_output=True,
        check=True,
        timeout=30,
    )
    assert result.stdout.splitlines() == [
        "read fruit.txt",
        "write out/count.txt",
        "simulation only: 3 decisions, reward 1.0",
    ]


def example(monkeypatch, name, *args):
    script = str(EXAMPLES / f"{name}.py")
    monkeypatch.setattr(sys, "argv", [script, *map(str, args)])
    runpy.run_path(script, run_name="__main__")


@pytest.fixture
def local_driver(monkeypatch):
    async def trial(self, decide):
        self.private = self.output / self.spec.id
        self.private.mkdir(parents=True)
        reply = await decide(
            {"model": self.plan.model.requested, "input": [{"type": "message"}]}
        )
        assert reply["output"][0]["name"] == "read"
        return gym.Outcome(status="graded", rewards={"reward": 0}, reward_valid=True)

    monkeypatch.setattr(HarborDriver, "__call__", trial)


def test_collect_and_dataset_examples(tmp_path, monkeypatch, local_driver, capsys):
    output = tmp_path / "run"
    example(monkeypatch, "collect", "--package", "unused", "--output", output)
    assert capsys.readouterr().out.splitlines() == [
        "practice-1 0.0 1",
        "practice-2 0.0 1",
    ]
    assert (output / "practice-2.jsonl").is_file()
    example(monkeypatch, "dataset", output / "0001.json", output / "0002.json")
    report = capsys.readouterr().out
    assert "2 training transitions" in report and "observation" not in report


def test_gymnasium_example_keeps_zero_grade(
    tmp_path, monkeypatch, local_driver, capsys
):
    output = tmp_path / "gym"
    example(monkeypatch, "gymnasium_loop", "--package", "unused", "--output", output)
    assert capsys.readouterr().out.strip() == "0.0 graded"
    assert gym.Trace.load(output / "trace.json").final.reward == 0


def test_openenv_client_example_uses_the_worker_session(
    tmp_path, monkeypatch, local_driver, capsys
):
    import uvicorn

    from openclaw_gym.openenv import create_app

    episode = gym.make(gym.Manifest.practice(), package="unused", output=tmp_path)
    server = uvicorn.Server(uvicorn.Config(create_app(episode), log_level="error"))

    async def serve():
        with socket.create_server(("127.0.0.1", 0)) as sock:
            task = asyncio.create_task(server.serve(sockets=[sock]))
            try:
                async with asyncio.timeout(15):
                    while not server.started:
                        if task.done():
                            task.result()
                            pytest.fail("OpenEnv worker stopped before startup")
                        await asyncio.sleep(0.01)
                    await asyncio.to_thread(
                        example,
                        monkeypatch,
                        "openenv_client",
                        "--port",
                        sock.getsockname()[1],
                    )
            finally:
                server.should_exit = True
                await task

    asyncio.run(serve())
    assert "0.0 graded" in capsys.readouterr().out
    assert gym.Trace.load(tmp_path / episode.trial.id / "trace.json").final.reward == 0


def test_local_plan_example_pins_the_selected_task(tmp_path, monkeypatch):
    source = gym.Manifest.practice().trial().task.path(None)
    task = shutil.copytree(source, tmp_path / "local/fruit")
    config = task / "task.toml"
    config.write_text(
        config.read_text().replace("openclaw-gym/fruit-count", "local/fruit")
    )
    plan = tmp_path / "plan.json"
    example(
        monkeypatch,
        "local_plan",
        "--template",
        EXAMPLES / "practice.json",
        "--output",
        plan,
        task,
    )
    pinned = gym.Manifest.load(plan)
    assert pinned.trial().task.name == "local/fruit"
    pinned.check_inputs(tmp_path)


def test_local_plan_rejects_tasks_from_different_roots(tmp_path, monkeypatch):
    source = gym.Manifest.practice().trial().task.path(None)
    paths = [
        shutil.copytree(source, tmp_path / root / "openclaw-gym/fruit-count")
        for root in ("first", "second")
    ]
    output = tmp_path / "plan.json"
    with pytest.raises(ValueError, match="TASKS_DIR"):
        example(
            monkeypatch,
            "local_plan",
            "--template",
            EXAMPLES / "practice.json",
            "--output",
            output,
            *paths,
        )
    assert not output.exists()

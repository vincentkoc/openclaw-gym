"""Exercise the Space protocol through OpenEnv, including zero and cancellation."""

import json
import sys

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from openclaw_gym.episode import Outcome
from openclaw_gym.space_assets import client
from openclaw_gym.space_assets.server import app


@pytest.fixture
def worker(monkeypatch):
    active = []

    async def run(plan, decide):
        assert not active
        active.append(plan.limits.episode_sec)
        request = {"model": plan.model.requested, "input": [{"type": "message"}]}
        try:
            for tool, result in (("read", "pear\nlime\npear\n"), ("write", "ok")):
                (call,) = (await decide(request))["output"]
                assert call["name"] == tool
                args = json.loads(call["arguments"])
                if tool == "read":
                    assert args == {"path": "fruit.txt"}
                else:
                    assert args["path"] == "out/count.txt"
                    assert args["content"].endswith("\n")
                    score = float(args["content"] == "2\n")
                request["input"] = [
                    {
                        "type": "function_call_output",
                        "call_id": call["call_id"],
                        "output": result,
                    }
                ]
            assert (await decide(request))["output"][0]["type"] == "message"
            return Outcome(
                status="graded", rewards={"reward": score}, reward_valid=True
            )
        finally:
            active.pop()

    monkeypatch.setattr(app, "drive", run)
    yield app.create_app(), active
    assert not active


@pytest.mark.parametrize(
    "action",
    [
        {"operation": "exec"},
        {"operation": "write"},
        {"operation": "write", "count": True},
        {"operation": "write", "count": -1},
        {"operation": "write", "count": "3"},
        {"operation": "read", "path": "elsewhere"},
        {"operation": "finish", "count": 3},
        {"response": {"output": []}},
    ],
)
def test_actions_only_accept_a_bounded_count_on_write(action):
    with pytest.raises(ValidationError):
        app.PracticeAction.model_validate(action)


def test_space_isolates_resets_disconnects_and_a_zero_score(worker):
    api, active = worker
    with TestClient(api) as web:
        assert "response" not in web.get("/schema").json()["action"]["properties"]
        with web.websocket_connect("/ws") as ws:
            ws.send_json({"type": "reset"})
            reset = ws.receive_json()["data"]
            assert reset["observation"]["next_operation"] == "read"
            assert "request" not in reset["observation"]
            assert active == [150]
            assert web.post("/reset", json={}).status_code == 409
            ws.send_json({"type": "step", "data": {"operation": "read"}})
            assert ws.receive_json()["data"]["observation"]["result"].count("pear") == 2
            ws.send_json({"type": "step", "data": {"operation": "write", "count": 9}})
            written = ws.receive_json()["data"]["observation"]
            assert written["next_operation"] == "finish"
            assert written["result"] is None
            ws.send_json({"type": "step", "data": {"operation": "finish"}})
            final = ws.receive_json()["data"]
            assert final["done"] and final["reward"] == 0
            assert final["observation"]["status"] == "graded" and not active
            for _ in range(2):
                ws.send_json({"type": "reset"})
                assert ws.receive_json()["data"]["observation"]["result"] is None
                assert active


def test_practice_client_computes_count_from_the_tool_result(worker, on_loopback):
    api, _ = worker
    assert on_loopback(api, client.play) == 1.0


def test_hf_play_connects_to_the_hosted_space_without_running_docker(
    worker, on_loopback, monkeypatch, capsys
):
    import openenv

    from openclaw_gym.cli import main

    api, _ = worker
    real_client = openenv.GenericEnvClient
    connections = []

    def invoke(port):
        def connect(**options):
            connections.append(options)
            return real_client(base_url=f"http://127.0.0.1:{port}")

        monkeypatch.setattr(openenv, "GenericEnvClient", connect)
        monkeypatch.setattr(
            sys,
            "argv",
            ["openclaw-gym", "hf", "play", "--space", "Example/fruit_count"],
        )
        main()

    on_loopback(api, invoke)
    assert connections == [
        {"base_url": "https://example-fruit-count.hf.space", "message_timeout_s": 180}
    ]
    assert json.loads(capsys.readouterr().out) == {"status": "graded", "reward": 1}


@pytest.mark.parametrize("space", ["name", "bad/repo/name", "https://example.org/s"])
def test_hf_play_refuses_ambiguous_space_ids(space):
    with pytest.raises(ValueError):
        client.play(space=space)


def test_episode_files_are_private_and_removed_on_interruption(tmp_path, monkeypatch):
    from openclaw_gym.space_assets.server import driver

    active = tmp_path / "active"
    workspace = tmp_path / "app"
    workspace.symlink_to(active / "app")
    monkeypatch.setattr(driver, "ACTIVE", active)
    monkeypatch.setattr(driver, "WORKSPACE", workspace)
    monkeypatch.setattr(driver, "PACKAGE", tmp_path)
    monkeypatch.setattr(driver.os, "geteuid", lambda: 65532)
    with pytest.raises(InterruptedError), driver._workspace() as home:
        assert home.stat().st_mode & 0o777 == 0o700
        assert workspace.stat().st_mode & 0o777 == 0o555
        assert (workspace / "fruit.txt").stat().st_mode & 0o777 == 0o444
        (workspace / "out/count.txt").write_text("0\n")
        (active / "logs/verifier/reward.txt").write_text("0\n")
        raise InterruptedError
    assert not active.is_symlink() and not home.exists()
    with driver._workspace() as fresh:
        assert fresh != home
        assert not (workspace / "out/count.txt").exists()
        assert not (active / "logs/verifier/reward.txt").exists()

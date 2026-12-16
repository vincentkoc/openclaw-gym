import asyncio
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from openclaw_gym.episode import Episode, Outcome
from openclaw_gym.harbor import HarborDriver
from openclaw_gym.manifest import Manifest
from openclaw_gym.openenv import OpenClawAction, OpenClawEnvironment, create_app
from openclaw_gym.trace import Trace

PLAN = Manifest.model_validate_json(Path("examples/practice.json").read_bytes())
REQUEST = {
    "model": PLAN.model.requested,
    "input": [{"type": "additional_tools", "tools": [{"name": "read"}]}],
}
RESPONSE = {"model": PLAN.model.resolved, "status": "completed", "output": []}


async def driver(decide):
    assert await decide(REQUEST) == RESPONSE
    return Outcome(status="graded", rewards={"reward": 0.75}, reward_valid=True)


def episode(run=driver):
    return Episode(PLAN, PLAN.trials[0], run)


def test_openenv_websocket_keeps_one_episode_until_harbor_grade():
    with TestClient(create_app(episode())) as client:
        schema = client.get("/schema").json()
        assert "response" in schema["action"]["properties"]
        with client.websocket_connect("/ws") as ws:
            ws.send_json(
                {
                    "type": "reset",
                    "data": {"episode_id": "test-id", "manifest": PLAN.digest},
                }
            )
            initial = ws.receive_json()["data"]
            assert not initial["done"] and initial["reward"] == 0
            assert initial["observation"]["request"]["input"] == REQUEST["input"]
            assert initial["metadata"]["manifest"] == PLAN.digest
            ws.send_json({"type": "step", "data": {"response": RESPONSE}})
            final = ws.receive_json()["data"]
            assert final["done"] and final["reward"] == 0.75
            assert (
                final["observation"]["terminated"]
                and not final["observation"]["truncated"]
            )
            assert final["observation"]["request"] is None
            assert final["observation"]["outcome"]["status"] == "graded"
            ws.send_json({"type": "state"})
            assert ws.receive_json()["data"] == {
                "episode_id": "test-id",
                "step_count": 1,
            }


def test_openenv_failure_has_no_grade_and_keeps_trace(tmp_path):
    spec = PLAN.trials[0]
    driver = HarborDriver(PLAN, spec, tmp_path / "missing.tgz", tmp_path)
    env = OpenClawEnvironment(episode(driver))
    with pytest.raises(ValueError, match="manifest"):
        env.reset(manifest="different")
    assert not list(tmp_path.iterdir())
    result = env.reset()
    assert result.done and result.truncated and result.reward is None
    trace = Trace.load(driver.private / "trace.json")
    assert trace.outcome.status == "setup_failed"
    assert result.outcome == trace.outcome.model_dump()
    assert result.metadata["attempt"] == trace.attempt
    env.close()


def test_repeated_reset_invalid_action_and_disconnected_session_cleanup():
    active = []

    async def run(decide):
        assert not active
        active.append(True)
        try:
            return await driver(decide)
        finally:
            await asyncio.sleep(0)
            active.pop()

    instance = episode(run)
    env = OpenClawEnvironment(instance)
    env.reset()
    env.reset()
    assert active == [True]
    final = env.step(OpenClawAction(response={}))
    assert final.done and final.truncated and final.reward is None
    assert final.outcome and final.outcome["status"] == "invalid_response"
    env.close()
    assert not active
    with (
        TestClient(create_app(instance)) as client,
        client.websocket_connect("/ws") as ws,
    ):
        ws.send_json({"type": "reset"})
        assert ws.receive_json()["type"] == "observation"
        assert active == [True]
        # A one-shot HTTP reset cannot abandon a live WebSocket attempt.
        assert client.post("/reset", json={}).status_code == 409
        ws.send_json({"type": "step", "data": {"response": RESPONSE}})
        assert ws.receive_json()["data"]["done"]
        ws.send_json({"type": "reset"})
        assert ws.receive_json()["type"] == "observation"
    assert not active and instance.outcome and instance.outcome.status == "cancelled"


def test_openenv_rejects_evaluation_at_construction():
    plan = PLAN.model_copy(update={"split": "evaluation"})
    with pytest.raises(ValueError, match="training"):
        create_app(Episode(plan, plan.trials[0], driver))


def test_client_step_deadline_joins_pending_attempt():
    cleaned = []

    async def run(decide):
        try:
            await decide(REQUEST)
            await asyncio.Event().wait()
        finally:
            cleaned.append(True)

    env = OpenClawEnvironment(episode(run))
    env.reset()
    with pytest.raises(TimeoutError):
        env.step(OpenClawAction(response=RESPONSE), timeout_s=0.05)
    assert cleaned == [True]
    env.reset()
    env.close()
    assert cleaned == [True, True]

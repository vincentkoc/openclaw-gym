import json
from pathlib import Path

import pytest

from openclaw_gym.episode import prepare_request
from openclaw_gym.manifest import Manifest
from openclaw_gym.policy import as_stream, launch, practice


def test_practice_decisions_and_wire():
    request = {"model": "fruit-counter-v1", "input": [{"type": "message"}]}
    for result, name in (("pear\nmelon\n", "read"), ("written", "write")):
        response = practice(request)
        call = response["output"][0]
        assert call["name"] == name
        if name == "write":
            assert json.loads(call["arguments"])["content"] == "1\n"
        events = [
            json.loads(line[6:])
            for line in as_stream(response).splitlines()
            if line.startswith(b"data: {")
        ]
        assert events[-1]["response"] == response
        request["input"] = [
            {
                "type": "function_call_output",
                "call_id": call["call_id"],
                "output": result,
            }
        ]
    assert practice(request)["output"][0]["type"] == "message"


def test_wire_preserves_a_refusal_without_fabricating_text():
    response = {
        "status": "completed",
        "output": [
            {
                "type": "message",
                "id": "m",
                "content": [{"type": "refusal", "refusal": "declined"}],
            }
        ],
    }
    events = [
        json.loads(line[6:])
        for line in as_stream(response).splitlines()
        if line.startswith(b"data: {")
    ]
    assert events[2]["part"] == {"type": "refusal", "refusal": ""}
    assert events[3]["type"] == "response.refusal.delta"
    assert events[3]["delta"] == "declined"
    assert events[-1]["response"] == response


@pytest.mark.parametrize(
    "thinking", ["off", "minimal", "low", "medium", "high", "xhigh"]
)
def test_declared_effort_reaches_the_native_model_and_matches_the_request(thinking):
    data = json.loads(Path("examples/practice.json").read_bytes())
    data["model"]["thinking"] = thinking
    plan = Manifest.model_validate_json(json.dumps(data))
    job = launch(plan, "read the input", {})
    model = job["config"]["models"]["providers"]["openai"]["models"][0]
    assert job["thinking"] == thinking
    assert model.get("reasoning", False) is (thinking != "off")

    request: dict[str, object] = {"model": plan.model.requested}
    if thinking != "off":
        assert prepare_request(plan, request, 0, 0) == "invalid_request"
        request["reasoning"] = {"effort": thinking}
    assert isinstance(prepare_request(plan, request, 0, 0), dict)
    other = "low" if thinking != "low" else "medium"
    request["reasoning"] = {"effort": other}
    assert prepare_request(plan, request, 0, 0) == "invalid_request"

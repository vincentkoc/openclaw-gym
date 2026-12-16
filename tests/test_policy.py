import json

from openclaw_gym.policy import as_stream, practice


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

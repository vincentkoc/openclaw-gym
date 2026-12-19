"""Local structured tool actions must keep the original gateway receipts."""

import asyncio
import json
from copy import deepcopy

import pytest

import openclaw_gym as gym
from openclaw_gym.accounting import accounting

MODEL = "example:tiny"
TOOL = {
    "type": "function",
    "name": "read",
    "parameters": {
        "type": "object",
        "properties": {"path": {"type": "string"}},
        "required": ["path"],
    },
}
SYSTEM = {
    "type": "message",
    "role": "system",
    "content": [{"type": "input_text", "text": "Native prompt."}],
}
USER = {
    "type": "message",
    "role": "user",
    "content": [{"type": "input_text", "text": "Read the file."}],
}
REQUEST = {"model": MODEL, "input": [SYSTEM, USER], "tools": [TOOL], "stream": True}


def local_plan(**changes):
    base = gym.Manifest.practice()
    model = dict(
        base.model.model_dump(),
        provider="ollama",
        requested=MODEL,
        resolved=MODEL,
        action_format="ollama-json-v1",
    )
    return gym.Manifest.training(
        trials=base.trials,
        openclaw=base.openclaw,
        model=gym.Model.model_validate({**model, **changes}),
        workspace_tools=("read",),
        limits=base.limits,
    )


def reply(text, n):
    return {
        "id": f"resp_{n}",
        "status": "completed",
        "model": MODEL,
        "service_tier": "default",
        "usage": {"input_tokens": 11, "output_tokens": 7, "total_tokens": 18},
        "output": [
            {
                "id": f"msg_{n}",
                "type": "message",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": text}],
            }
        ],
    }


def test_json_tool_roundtrip_preserves_prompt_history_and_both_receipts():
    plan = local_plan()
    assert plan.digest != local_plan(action_format=None).digest
    sent = []
    before = deepcopy(REQUEST)
    replies = [
        reply('{"tool":"read","arguments":{"path":"fruit.txt"}}', 1),
        reply('{"finish":"Done."}', 2),
    ]

    async def gateway(reader, writer):
        raw = await reader.readuntil(b"\r\n\r\n")
        assert b"authorization:" not in raw.lower()
        size = next(
            int(line.split(b":")[1])
            for line in raw.lower().splitlines()
            if line.startswith(b"content-length:")
        )
        sent.append(json.loads(await reader.readexactly(size)))
        body = json.dumps(replies[len(sent) - 1]).encode()
        writer.write(
            f"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {len(body)}\r\n\r\n".encode()
            + body
        )
        await writer.drain()
        writer.close()
        await writer.wait_closed()

    async def driver(decide):
        first = await decide(REQUEST)
        (item,) = first["output"]
        assert item["type"] == "function_call" and item["name"] == "read"
        assert json.loads(item["arguments"]) == {"path": "fruit.txt"}
        result = {
            "type": "function_call_output",
            "call_id": item["call_id"],
            "output": "pear",
        }
        second = await decide(dict(REQUEST, input=[SYSTEM, USER, item, result]))
        assert second["output"][0]["content"][0]["text"] == "Done."
        return gym.Outcome(status="graded", rewards={"reward": 1.0}, reward_valid=True)

    async def run():
        server = await asyncio.start_server(gateway, "127.0.0.1", 0)
        async with server:
            port = server.sockets[0].getsockname()[1]
            env = gym.Episode(plan, plan.trial(), driver)
            final = await asyncio.wait_for(
                env.rollout(
                    gym.ResponsesPolicy(f"http://127.0.0.1:{port}/v1/responses")
                ),
                5,
            )
        assert final.reward == 1 and len(sent) == 2 and REQUEST == before
        for turn, wire, raw in zip(env.turns, sent, replies, strict=True):
            assert "tools" not in wire and not wire["stream"] and not wire["store"]
            assert wire["temperature"] == 0 and "instructions" not in wire
            assert wire["input"][0]["content"][0]["text"].startswith("Native prompt.")
            assert wire["input"][1:] == turn.request["input"][1:]
            assert wire["text"]["format"]["type"] == "json_schema"
            assert (
                turn.response
                and turn.response["id"] == raw["id"]
                and turn.response["usage"] == raw["usage"]
            )
        assert accounting(plan, env.turns)["charged_tokens"] == 36
        assert final.info
        trace = gym.Trace(
            schema_version="openclaw-gym/trace-v1",
            manifest=plan,
            manifest_digest=plan.digest,
            gateway_receipts=True,
            trial_id=plan.trial().id,
            attempt="local",
            phase_ms={},
            elapsed_ms=env.elapsed_ms,
            turns=tuple(env.turns),
            outcome=final.info,
        )
        data = trace.model_dump(mode="json")
        del data["gateway_receipts"]
        with pytest.raises(ValueError, match="require gateway receipts"):
            gym.Trace.model_validate_json(json.dumps(data))

    asyncio.run(run())


@pytest.mark.parametrize(
    "text",
    [
        '{"tool":"write","arguments":{"path":"x"}}',
        '{"tool":"read","arguments":{"path":42}}',
        '{"tool":"read","arguments":{},"finish":"ignored"}',
        '{"tool":"exec","tool":"read","arguments":{"path":"x"}}',
        '{"finish":""}',
        '{"tool":',
    ],
)
def test_invalid_generation_cannot_run_a_tool_or_release_a_hold(text):
    plan = local_plan()
    sent = []

    class Local(gym.ResponsesPolicy):
        async def __call__(self, observation):
            sent.append(observation)
            return reply(text, 1)

    async def driver(decide):
        await decide(REQUEST)
        pytest.fail("invalid action reached OpenClaw")

    env = gym.Episode(plan, plan.trial(), driver)
    final = asyncio.run(env.rollout(Local("http://127.0.0.1:1234/v1/responses")))
    assert final.truncated and final.reward is None and len(sent) == 1
    assert (
        env.turns[0].response is None
        and accounting(plan, env.turns)["held_requests"] == 1
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"thinking": "medium"},
        {"provider": "openai"},
        {"resolved": None},
        {"service_tier": "priority"},
        {"requested": "test:cloud", "resolved": "test:cloud"},
    ],
)
def test_structured_profile_requires_a_pinned_local_model(changes):
    with pytest.raises(ValueError):
        local_plan(**changes)


def test_structured_request_cannot_drop_tools_or_session_context():
    from openclaw_gym._ollama import structured_request

    with pytest.raises(ValueError):
        gym.Manifest.model_validate(
            {**local_plan().model_dump(), "workspace_tools": None}
        )
    for change in (
        {"tools": [TOOL, dict(TOOL, name="other")]},
        {"instructions": "second system message"},
        {"previous_response_id": "previous"},
        {"input": [SYSTEM, USER, {"type": "additional_tools"}]},
    ):
        with pytest.raises(ValueError):
            structured_request({**REQUEST, **change}, ("read",))


def test_structured_rollout_rejects_remote_auth_and_manual_use_before_start():
    plan = local_plan()

    async def driver(decide):
        pytest.fail("unexpected launch")

    env = gym.Episode(plan, plan.trial(), driver)
    for policy in (
        gym.ResponsesPolicy("https://example.invalid/v1/responses"),
        gym.ResponsesPolicy("http://127.0.0.1:1234/v1/responses", "private"),
        gym.practice,
    ):
        with pytest.raises(ValueError, match="loopback"):
            asyncio.run(env.rollout(policy))
    with pytest.raises(ValueError, match="loopback"):
        asyncio.run(env.reset())

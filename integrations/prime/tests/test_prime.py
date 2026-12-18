"""Run Prime's loader, rollout, interceptor and scoring against loopback peers."""

import asyncio
from contextlib import asynccontextmanager
from importlib.metadata import distribution
from pathlib import Path
from typing import Any

import pytest
import verifiers.v1 as vf
from aiohttp import web

MANIFEST = "sha256:" + "a" * 64
MODEL = "counter-v1"
TOOL = {
    "type": "function",
    "name": "read",
    "parameters": {"type": "object", "properties": {}},
}
REQUEST: dict[str, Any] = {
    "model": MODEL,
    "input": [
        {
            "type": "message",
            "role": "user",
            "content": [
                {"type": "input_text", "text": "Count the "},
                {"type": "input_text", "text": "items"},
            ],
        },
        {"type": "additional_tools", "tools": [TOOL]},
    ],
    "stream": True,
    "store": False,
    "max_output_tokens": 256,
}
RESPONSE: dict[str, Any] = {
    "id": "resp_one",
    "object": "response",
    "model": MODEL,
    "created_at": 1,
    "status": "completed",
    "output": [
        {
            "id": "msg_one",
            "status": "completed",
            "type": "message",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "Three."}],
        }
    ],
    "usage": {
        "input_tokens": 20,
        "output_tokens": 3,
        "total_tokens": 23,
        "input_tokens_details": {"cached_tokens": 7},
    },
}


def test_prime_wheel_carries_the_same_license_as_gym():
    package = distribution("openclaw-gym-prime")
    assert package.metadata["License-Expression"] == "MIT"
    notice = Path(__file__).resolve().parents[3] / "LICENSE"
    assert package.read_text("licenses/LICENSE") == notice.read_text()


@asynccontextmanager
async def peers(mode, generate=None):
    calls, actions, resets = [], [], []

    async def provider(request):
        calls.append(await request.json())
        if mode == "chat":
            assert request.path == "/v1/chat/completions"
            return web.json_response(
                {
                    "id": "chat-test",
                    "model": MODEL,
                    "created": 1,
                    "object": "chat.completion",
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "stop",
                            "message": {"role": "assistant", "content": "Three."},
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 20,
                        "completion_tokens": 3,
                        "total_tokens": 23,
                        "prompt_tokens_details": {"cached_tokens": 7},
                    },
                }
            )
        if mode == "unknown":
            return web.json_response({**RESPONSE, "usage": None})
        if mode == "inconsistent":
            return web.json_response(
                {**RESPONSE, "usage": {**RESPONSE["usage"], "total_tokens": 1}}
            )
        if mode in ("overreason", "boolean-cache"):
            usage = dict(RESPONSE["usage"])
            if mode == "overreason":
                usage["output_tokens_details"] = {"reasoning_tokens": 4}
            else:
                usage["input_tokens_details"] = {"cached_tokens": True}
            return web.json_response({**RESPONSE, "usage": usage})
        if mode == "anonymous":
            return web.json_response({**RESPONSE, "model": ""})
        return web.json_response(RESPONSE)

    async def worker(request):
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        first = await ws.receive_json()
        resets.append(first)
        meta = {
            "manifest": "other" if mode == "mismatch" else MANIFEST,
            "trial": "practice-1",
            "attempt": "gym-one",
        }
        await ws.send_json(
            {
                "type": "observation",
                "data": {
                    "observation": {"request": REQUEST},
                    "done": False,
                    "reward": 0.0,
                    "metadata": meta,
                },
            }
        )
        async for event in ws:
            op = event.json()
            if op["type"] == "close":
                break
            actions.append(op["data"]["response"])
            if generate and len(actions) == 1:
                (call,) = actions[-1]["output"]
                following = [
                    *REQUEST["input"],
                    call,
                    {
                        "type": "function_call_output",
                        "call_id": call["call_id"],
                        "output": [{"type": "input_text", "text": "pears"}],
                    },
                ]
                await ws.send_json(
                    {
                        "type": "observation",
                        "data": {
                            "observation": {"request": {**REQUEST, "input": following}},
                            "done": False,
                            "reward": 0.0,
                            "metadata": meta,
                        },
                    }
                )
                continue
            failed = mode == "truncated"
            await ws.send_json(
                {
                    "type": "observation",
                    "data": {
                        "observation": {
                            "request": None,
                            "terminated": not failed,
                            "truncated": failed,
                            "outcome": {
                                "status": "verifier_failed" if failed else "graded",
                                "reward_valid": not failed,
                            },
                        },
                        "done": True,
                        "reward": None if failed else 0.0 if mode == "zero" else 0.75,
                        "metadata": meta,
                    },
                }
            )
        return ws

    app = web.Application()
    app.router.add_post("/v1/responses", provider)
    app.router.add_post("/v1/chat/completions", provider)
    app.router.add_get("/ws", worker)
    if generate:
        app.router.add_post("/inference/v1/generate", generate)
    runner = web.AppRunner(app)
    await runner.setup()
    try:
        await web.TCPSite(runner, "127.0.0.1", 0).start()
        yield runner.addresses[0][1], calls, actions, resets
    finally:
        await runner.cleanup()


def environment(port, *, chat=False):
    agent: dict[str, Any] = {"runtime": {"type": "subprocess"}}
    if chat:
        agent["harness"] = {"id": "openclaw-gym-prime", "dialect": "chat_completions"}
    config = vf.SingleAgentEnvConfig.model_validate(
        {
            "taskset": {"id": "openclaw-gym-prime", "port": port, "manifest": MANIFEST},
            "agent": agent,
        }
    )
    return vf.SingleAgentEnv(config)


async def rollout(mode):
    async with peers(mode) as (port, calls, actions, resets):
        env = environment(port, chat=mode == "chat")
        context = vf.ModelContext(
            model="different" if mode == "model" else MODEL,
            sampling=vf.SamplingConfig(
                max_tokens=None
                if mode == "unbounded"
                else 512
                if mode == "override"
                else 256,
                reasoning_effort="medium" if mode == "effort" else None,
            ),
            client=vf.EvalClientConfig(
                base_url=f"http://127.0.0.1:{port}/v1",
                api_key_var="UNSET_GYM_TEST_ONLY",
            ),
        )
        (task,) = list(env.taskset)
        async with asyncio.timeout(30), env.serving():
            episode = await env.run_episode(task, context)
        return episode, calls, actions, resets


@pytest.mark.parametrize(("mode", "grade"), [("positive", 0.75), ("zero", 0.0)])
def test_verifiers_intercepts_full_responses_and_scores_the_harbor_grade(mode, grade):
    episode, calls, actions, resets = asyncio.run(rollout(mode))
    assert episode.ok, (episode.errors, [t.errors for t in episode.traces])
    (trace,) = episode.traces
    assert trace.ok and not trace.is_dropped
    assert trace.reward == grade and trace.rewards["harbor"] is not None
    assert len(resets) == 1 and resets[0]["data"]["manifest"] == MANIFEST
    assert len(calls) == 1 and calls[0]["input"] == REQUEST["input"]
    assert calls[0]["max_output_tokens"] == 256 and not calls[0]["store"]
    assert trace.info["gym_attempt"] == "gym-one"
    assert len(trace.calls) == 1 and trace.calls[0].usage is not None
    assert trace.calls[0].usage.input_tokens == 20
    assert trace.calls[0].usage.cached_input_tokens == 7
    assert trace.calls[0].usage.completion_tokens == 3
    assert actions == [RESPONSE]


@pytest.mark.parametrize(
    ("mode", "expected_calls"),
    [
        ("mismatch", 0),
        ("model", 0),
        ("unbounded", 0),
        ("override", 0),
        ("effort", 0),
        ("unknown", 1),
        ("inconsistent", 1),
        ("overreason", 1),
        ("boolean-cache", 1),
        ("anonymous", 1),
        ("truncated", 1),
    ],
)
def test_ungraded_rollouts_are_dropped(mode, expected_calls):
    episode, calls, actions, _ = asyncio.run(rollout(mode))
    assert not episode.ok
    assert len(calls) == expected_calls
    assert len(actions) == (1 if mode == "truncated" else 0)
    (trace,) = episode.traces
    assert trace.is_dropped and trace.rewards.get("harbor") is None


def test_explicit_chat_client_preserves_inline_tools_and_cached_tokens():
    episode, calls, actions, _ = asyncio.run(rollout("chat"))
    assert episode.ok, [t.errors for t in episode.traces]
    (body,) = calls
    assert body["messages"] == [{"role": "user", "content": "Count the items"}]
    assert body["max_tokens"] == 256 and not body["stream"] and not body["store"]
    (tool,) = body["tools"]
    assert tool["type"] == "function" and tool["function"]["name"] == "read"
    assert tool["function"]["parameters"] == TOOL["parameters"]
    (action,) = actions
    assert action["id"] == "chat-test"
    assert action["usage"] == RESPONSE["usage"]
    assert action["output"][0]["content"][0]["text"] == "Three."

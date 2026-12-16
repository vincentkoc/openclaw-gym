"""Run Prime's loader, rollout, interceptor and scoring against loopback peers."""

import asyncio
from contextlib import asynccontextmanager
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
REQUEST = {
    "model": MODEL,
    "input": [
        {"type": "message", "role": "user", "content": "Count the items"},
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


@asynccontextmanager
async def peers(mode):
    calls, actions, resets = [], [], []

    async def provider(request):
        calls.append(await request.json())
        if mode == "unknown":
            return web.json_response({**RESPONSE, "usage": None})
        if mode == "inconsistent":
            return web.json_response(
                {**RESPONSE, "usage": {**RESPONSE["usage"], "total_tokens": 1}}
            )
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
    app.router.add_get("/ws", worker)
    runner = web.AppRunner(app)
    await runner.setup()
    try:
        await web.TCPSite(runner, "127.0.0.1", 0).start()
        yield runner.addresses[0][1], calls, actions, resets
    finally:
        await runner.cleanup()


def environment(port):
    config = vf.SingleAgentEnvConfig.model_validate(
        {
            "taskset": {"id": "openclaw-gym-prime", "port": port, "manifest": MANIFEST},
            "agent": {"runtime": {"type": "subprocess"}},
        }
    )
    return vf.SingleAgentEnv(config)


async def rollout(mode):
    async with peers(mode) as (port, calls, actions, resets):
        env = environment(port)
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
    assert trace.ok and trace.reward == grade and trace.rewards["harbor"] is not None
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
    "mode",
    [
        "truncated",
        "mismatch",
        "model",
        "unbounded",
        "override",
        "effort",
        "unknown",
        "inconsistent",
        "anonymous",
    ],
)
def test_truncated_worker_or_wrong_identity_never_scores(mode):
    episode, calls, actions, _ = asyncio.run(rollout(mode))
    assert not episode.ok
    assert len(calls) == (
        1 if mode in {"truncated", "unknown", "inconsistent", "anonymous"} else 0
    )
    assert len(actions) == (1 if mode == "truncated" else 0)
    assert all(t.rewards.get("harbor") is None for t in episode.traces)

"""Exercise real loopback HTTP and the same rollout the command line uses."""

import asyncio
import json
from contextlib import asynccontextmanager

import httpx
import pytest

from openclaw_gym.accounting import accounting
from openclaw_gym.cli import run_command
from openclaw_gym.episode import Episode, Outcome, Payload
from openclaw_gym.gateway import ResponsesPolicy
from openclaw_gym.harbor import HarborDriver
from openclaw_gym.manifest import Manifest
from openclaw_gym.policy import as_stream
from openclaw_gym.trace import Trace

DATA = Manifest.practice().model_dump(mode="json")
DATA["usd_per_million"] = {"input": 2, "cached_input": 1, "output": 4}
DATA["model"].update(provider="trainer", resolved=None, service_tier="priority")
PLAN = Manifest.model_validate_json(json.dumps(DATA))
REQUEST = {
    "model": PLAN.model.requested,
    "input": [
        {"type": "additional_tools", "tools": [{"type": "function", "name": "read"}]},
        {"type": "message", "content": "synthetic input"},
    ],
    "stream": True,
}
RESPONSE: Payload = {
    "id": "resp_local",
    "status": "completed",
    "output": [],
    "model": "snapshot",
    "service_tier": "default",
    "usage": {
        "input_tokens": 9,
        "output_tokens": 2,
        "input_tokens_details": {"cached_tokens": 4},
        "output_tokens_details": {"reasoning_tokens": 2},
    },
}
GRADE = Outcome(status="graded", rewards={"reward": 1.0}, reward_valid=True)


@pytest.mark.parametrize(
    "mode",
    [
        "stream",
        "json",
        "duplicate",
        "truncated",
        "rejected",
        "server_error",
        "no_usage",
        "no_id",
        "no_tier",
        "no_model",
        "bad_total",
        "bad_cache_json",
        "bad_reasoning",
        "conflicting_id",
        "late_error",
        "incomplete",
    ],
)
def test_host_policy_preserves_native_tools_and_closes_uncertain_requests(mode):
    received = []

    async def serve(reader, writer):
        header = (await reader.readuntil(b"\r\n\r\n")).decode()
        fields = dict(
            line.lower().split(": ", 1) for line in header.splitlines()[1:] if line
        )
        raw = await reader.readexactly(int(fields["content-length"]))
        received.append(
            (header.splitlines()[0], fields.get("authorization"), json.loads(raw))
        )
        code = "429 Too Many Requests" if mode == "rejected" else "200 OK"
        if mode == "server_error":
            code = "500 Internal Server Error"
        reply = dict(RESPONSE)
        if mode.startswith("no_"):
            reply.pop("service_tier" if mode == "no_tier" else mode[3:])
        elif mode == "bad_total":
            reply.update(usage=dict(RESPONSE["usage"], total_tokens=700))
        elif mode == "bad_cache_json":
            reply["usage"] = dict(
                RESPONSE["usage"], input_tokens_details={"cached_tokens": 10}
            )
        elif mode == "bad_reasoning":
            reply["usage"] = dict(
                RESPONSE["usage"], output_tokens_details={"reasoning_tokens": 3}
            )
        elif mode == "incomplete":
            reply.update(status="incomplete")
        body = as_stream(reply)
        if mode == "server_error":
            body = b'{"error":"private provider diagnostics"}'
        content_type = "text/event-stream"
        if mode in ("json", "incomplete", "bad_cache_json"):
            body = json.dumps(reply).encode()
            content_type = "application/json"
        elif mode == "duplicate":
            body += body
        elif mode == "truncated":
            body = body[: body.index(b"event: response.completed")]
        elif mode == "conflicting_id":
            body = body.replace(b"resp_local", b"resp_other", 1)
        elif mode == "late_error":
            body += b'data: {"type":"response.error"}\n\n'
        writer.write(
            f"HTTP/1.1 {code}\r\nContent-Type: {content_type}; charset=utf-8\r\nContent-Length: {len(body)}\r\n\r\n".encode()
            + body
        )
        await writer.drain()
        writer.close()
        await writer.wait_closed()

    async def driver(decide):
        answer = await decide(REQUEST)
        assert answer == RESPONSE, "unsettled response reached agent"
        return GRADE

    async def exercise():
        server = await asyncio.start_server(serve, "127.0.0.1", 0)
        async with server:
            port = server.sockets[0].getsockname()[1]
            policy = ResponsesPolicy(
                f"http://127.0.0.1:{port}/v1/responses", "test-only"
            )
            env = Episode(PLAN, PLAN.trials[0], driver)
            end = await asyncio.wait_for(env.rollout(policy), 5)
        assert received == [
            (
                "POST /v1/responses HTTP/1.1",
                "bearer test-only",
                dict(
                    REQUEST,
                    store=False,
                    max_output_tokens=4096,
                    service_tier="priority",
                ),
            )
        ]
        assert "test-only" not in env.turns[0].model_dump_json()
        assert end.info and "private" not in end.info.model_dump_json()
        if mode in ("rejected", "server_error"):
            assert end.info.error_type == "HTTPStatusError"
        assert end.info.gateway_http_status == {
            "rejected": 429,
            "server_error": 500,
        }.get(mode)
        assert PLAN.model.resolved is None
        report = accounting(PLAN, env.turns)
        if mode in ("stream", "json"):
            assert report["held_tokens"] == report["held_requests"] == 0
            assert end.terminated and end.reward == 1 and env.turns[0].usage.total == 11
            assert report["charged_tokens"] == 11
            assert report["observed_estimate_usd"] == pytest.approx(
                (5 * 2 + 4 * 1 + 2 * 4) / 1e6
            )
            assert report["invoice_usd"] is None
        else:
            assert end.info and end.info.status == "policy_failed"
            assert end.truncated and end.reward is None
            assert env.turns[0].response is None
            assert report["held_requests"] == 1
            assert report["held_tokens"] == report["reserved_tokens"] == 69632
            assert report["held_reservation_usd"] == pytest.approx(147456 / 1_000_000)
            assert report["invoice_usd"] is report["observed_estimate_usd"] is None

    asyncio.run(exercise())


def test_receipt_identity_is_local_to_a_rollout_and_missing_cache_is_unknown(
    monkeypatch,
):
    @asynccontextmanager
    async def gateway(self, request):
        yield httpx.Response(
            200,
            headers={"Content-Type": "application/json"},
            json=dict(RESPONSE, usage={"input_tokens": 3, "output_tokens": 0}),
        )

    async def driver(decide):
        await decide(REQUEST)
        return GRADE

    async def exercise():
        env = Episode(PLAN, PLAN.trials[0], driver)
        policy = ResponsesPolicy("http://127.0.0.1/responses")
        for _ in range(2):
            assert (await env.rollout(policy)).terminated
            report = accounting(PLAN, env.turns)
            assert report["charged_tokens"] == 3 and report["held_tokens"] == 0
            assert report["tokens"] == {"input": 3, "output": 0, "cached": None}
            assert report["observed_estimate_usd"] is None

    monkeypatch.setattr(ResponsesPolicy, "_request", gateway)
    asyncio.run(exercise())


@pytest.mark.parametrize("mime", ["application/json", "text/event-stream"])
def test_buffered_reused_receipt_holds_only_second_turn_and_stops_plan(
    tmp_path, monkeypatch, mime, capsys
):
    first = DATA["trials"][0]
    plan = Manifest.model_validate_json(
        json.dumps(dict(DATA, trials=[first, dict(first, id="second")]))
    )
    delivered = []
    calls = []

    @asynccontextmanager
    async def gateway(self, request):
        calls.append(request)
        body = (
            json.dumps(RESPONSE).encode()
            if mime == "application/json"
            else as_stream(RESPONSE)
        )
        yield httpx.Response(200, headers={"Content-Type": mime}, content=body)

    async def trial(self, decide):
        self.private = tmp_path / self.spec.id
        for cap in (32, 64):
            delivered.append(await decide(dict(REQUEST, max_output_tokens=cap)))
        return GRADE

    monkeypatch.setattr(ResponsesPolicy, "_request", gateway)
    monkeypatch.setattr(HarborDriver, "__call__", trial)
    output = tmp_path / "run"
    assert (
        run_command(
            plan, package=tmp_path, output=output, gateway="http://127.0.0.1/responses"
        )
        == 1
    )
    assert len(calls) == 2 and delivered == [RESPONSE]
    assert not (output / "0002.json").exists()
    trace = Trace.load(output / "0001.json")
    assert trace.outcome.status == "invalid_response"
    assert trace.turns[-1].response is None
    assert list(trace.replay())[-1].reward is None
    totals = json.loads(capsys.readouterr().out)["accounting"]
    assert totals == trace.summary()["accounting"]
    assert totals["held_requests"] == 1 and totals["held_tokens"] == 65536 + 64
    assert totals["reserved_tokens"] == 2 * 65536 + 32 + 64
    assert totals["charged_tokens"] == 11 + 65536 + 64
    assert totals["coverage"] == {"input": 1, "cached": 1, "output": 1}
    assert totals["held_reservation_usd"] == pytest.approx((65536 * 2 + 64 * 4) / 1e6)
    assert totals["observed_estimate_usd"] is totals["invoice_usd"] is None


def test_agent_deadline_cancels_an_in_flight_policy():
    closed = []

    async def driver(decide):
        async with asyncio.timeout(0.1):
            await decide(REQUEST)
        return GRADE

    async def sample(observation):
        try:
            await asyncio.Event().wait()
        finally:
            closed.append("policy")

    env = Episode(PLAN, PLAN.trials[0], driver)
    frame = asyncio.run(env.rollout(sample))
    assert closed == ["policy"] and frame.info and frame.info.status == "timeout"
    assert env.turns[0].response is None


@pytest.mark.parametrize(
    "url",
    [
        "http://example.invalid/v1/responses",
        "https://example.invalid/v1/responses?key=value",
        "https://user@localhost/responses",
        "http://127.0.0.1:8080/unrelated",
    ],
)
def test_explicit_gateway_url(url):
    with pytest.raises(ValueError, match="Responses URL"):
        ResponsesPolicy(url)


@pytest.mark.parametrize("mode", ["timeout", "policy_failed", "budget_exhausted"])
def test_gateway_plan_does_not_submit_next_trial_on_uncertainty(
    tmp_path, monkeypatch, mode, capsys
):
    first = DATA["trials"][0]
    plan = Manifest.model_validate_json(
        json.dumps(dict(DATA, trials=[first, dict(first, id="second")]))
    )
    submitted = []
    cleaned = []

    async def run_trial(self, decide):
        self.private = tmp_path / "attempt"
        try:
            await decide(REQUEST)
        finally:
            cleaned.append(self.spec.id)
        return GRADE

    async def policy(request):
        submitted.append(request)
        if mode == "timeout":
            raise TimeoutError
        if mode == "policy_failed":
            raise ValueError
        return dict(RESPONSE, usage={"input_tokens": 100000, "output_tokens": 2})

    monkeypatch.setattr(HarborDriver, "__call__", run_trial)
    monkeypatch.setattr(
        ResponsesPolicy, "__call__", lambda self, request: policy(request)
    )
    output = tmp_path / "run"
    assert (
        run_command(
            plan, package=tmp_path, output=output, gateway="http://127.0.0.1/responses"
        )
        == 1
    )
    assert len(submitted) == 1 and cleaned == [first["id"]]
    assert not (output / "0002.json").exists()
    summary = json.loads(capsys.readouterr().out)
    assert summary["status"] == mode
    assert summary["accounting"]["held_tokens"] == 69632

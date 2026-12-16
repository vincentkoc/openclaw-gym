"""SSE validation, IPC backpressure and failure accounting."""

import asyncio
import json
from unittest.mock import MagicMock

import pytest

from openclaw_gym.episode import Outcome
from openclaw_gym.gateway import ResponsesPolicy
from openclaw_gym.harbor import HarborDriver
from openclaw_gym.streaming import BLOCK, FINAL, exchange

from .fixtures import (
    delta,
    evaluation,
    parse,
    prefix,
    terminal,
)

GRADE = Outcome(status="graded", rewards={"reward": 0}, reward_valid=True)


@pytest.mark.parametrize(
    "fault", [None, "overlap", "wrong-ack", "eof", "final-eof", "cancel"]
)
def test_pipe_requires_one_matching_ack_per_bounded_block(fault):
    import struct
    from hashlib import sha256

    async def exercise():
        reader = asyncio.StreamReader()
        writer = MagicMock(spec=asyncio.StreamWriter)
        writes = asyncio.Queue()
        writer.write.side_effect = writes.put_nowait
        settled = []
        # Protocol unit only. This listener has no Compose project or PID.
        observed = MagicMock()

        async def serve(i, send):
            await send(b"x" * (BLOCK + 1), True)
            settled.append(i)

        async with asyncio.timeout(3):
            exchange_task = asyncio.create_task(
                exchange(reader, writer, serve, on_ack=observed)
            )
            reader.feed_data(b"gym-request 1\n")
            first = await writes.get()
            assert struct.unpack(">III", first[:12]) == (1, 1, BLOCK)
            assert len(first) == 12 + BLOCK
            await asyncio.sleep(0)
            assert writes.empty() and not settled
            observed.assert_not_called()
            if fault == "overlap":
                reader.feed_data(b"gym-request 2\n")
            elif fault == "wrong-ack":
                reader.feed_data(b"gym-ack 2 1\n")
            elif fault == "cancel":
                reader.feed_data(b"gym-cancel 1\n")
            elif fault != "eof":
                reader.feed_data(b"gym-ack 1 1\n")
                assert await writes.get() == struct.pack(">III", 1, 2, FINAL | 1) + b"x"
                observed.assert_called_once_with(
                    1, 1, False, sha256(first[12:]).hexdigest()
                )
                assert not settled
                if not fault:
                    reader.feed_data(b"gym-ack 1 2\n")
            reader.feed_eof()
            if fault:
                with pytest.raises(RuntimeError, match="stream failed"):
                    await exchange_task
                assert not settled
                assert observed.call_count == (1 if fault == "final-eof" else 0)
            else:
                await exchange_task
                assert settled == [1]
                observed.assert_called_with(1, 2, True, sha256(b"x").hexdigest())
            writer.close.assert_called_once()

    asyncio.run(exercise())


@pytest.mark.parametrize(
    "wire",
    [
        b'data: {"type":"error"}\n\n',
        b'data: {"type":"response.incomplete"}\n\n',
        b'event: response.completed\ndata: {"type":"response.output_text.delta"}\n\n',
        b"data: [DONE]\n\n",
        b'data: {"type":"response.created","response":{"id":"other"}}\n\n'
        + terminal(1),
        b'data: {"type":"response.output_text.delta","response_id":"other"}\n\n'
        + terminal(1),
        terminal(1, service_tier=None),
        terminal(1, model=None),
        terminal(1, id=None),
        terminal(1, usage=None),
        terminal(
            1,
            usage={
                "input_tokens": 2,
                "output_tokens": 1,
                "output_tokens_details": {"reasoning_tokens": 2},
            },
        ),
        terminal(
            1,
            usage={
                "input_tokens": 1,
                "output_tokens": 0,
                "input_tokens_details": {"cached_tokens": 9},
            },
        ),
        terminal(1, status="incomplete"),
        terminal(1)[:-1],
        terminal(1) + b"data: [DONE]\n\n",
        terminal(1) + b": truncated",
        terminal(1) + b'data: {"type":"error"}\n\n',
        b"\xef\xbb\xbf" + terminal(1, usage=None).split(b"\r\n", 1)[1],
    ],
)
def test_malformed_sse_never_releases_a_completion(wire):
    from openclaw_gym.gateway import _records, _relay

    async def chunks():
        # Split at every byte, including CRLF and the UTF-8 marker.
        for char in wire:
            yield bytes([char])

    async def send(data, final):
        assert not final and b"response.completed" not in data and b"[DONE]" not in data

    async def exercise():
        with pytest.raises(ValueError):
            await _relay(_records(chunks()), send)

    asyncio.run(exercise())


def test_fragmented_sse_preserves_the_original_wire_and_bounds_incomplete_events(
    monkeypatch,
):
    from openclaw_gym import gateway

    async def exercise():
        received = bytearray()
        expected = b"\xef\xbb\xbf" + prefix(1)

        async def send(data, final):
            assert not final
            received.extend(data)

        async def chunks(data):
            for char in data:
                yield bytes([char])

        action, pending = await gateway._relay(
            gateway._records(chunks(expected + terminal(1))), send
        )
        assert action["id"] == "resp_1" and pending == terminal(1)
        assert received == expected
        monkeypatch.setattr(gateway, "MAX_EVENT_BYTES", 64)
        with pytest.raises(ValueError, match="too large"):
            await gateway._relay(gateway._records(chunks(b"x" * 65)), send)

    asyncio.run(exercise())


def test_bare_cr_dispatches_without_waiting_for_another_byte():
    from openclaw_gym.gateway import _records, _relay

    seen = bytearray()
    event = delta(1).replace(b"\r\n", b"\r")

    async def chunks():
        yield event
        assert seen == event
        yield terminal(1)

    async def send(data, final):
        seen.extend(data)

    async def exercise():
        response, tail = await _relay(_records(chunks()), send)
        assert response["id"] == "resp_1" and tail == terminal(1)

    asyncio.run(exercise())


@pytest.mark.parametrize("fault", ["lost-ack", "reused-id", "json"])
def test_uncertain_gateway_turn_stops_the_plan_and_survives_replay(
    tmp_path, monkeypatch, fault
):
    from contextlib import asynccontextmanager

    import httpx

    from openclaw_gym import run
    from openclaw_gym.manifest import Exporter
    from openclaw_gym.trace import Trace

    raw = evaluation()
    raw["evaluation"]["transport"] = "incremental-sse"
    raw["trials"].append({**raw["trials"][0], "id": "next"})
    p = parse(raw)
    calls = []
    delivered = []

    @asynccontextmanager
    async def gateway(self, request):
        calls.append(request)
        mime = "application/json" if fault == "json" else "text/event-stream"
        yield httpx.Response(200, headers={"Content-Type": mime}, content=terminal(1))

    async def emit(data, final):
        assert final and data == terminal(1)
        if fault == "lost-ack":
            raise BrokenPipeError
        delivered.append(data)

    async def driver(self, decide):
        self.private = tmp_path / self.spec.id
        request = {
            "model": "test-model",
            "reasoning": {"effort": "medium"},
            "stream": True,
        }
        try:
            await decide(request, send=emit)
            await decide(request, send=emit)
        except RuntimeError:
            pass  # Even if Harbor returns a grade, uncertainty must win.
        return GRADE

    monkeypatch.setattr(ResponsesPolicy, "_request", gateway)
    monkeypatch.setattr(HarborDriver, "__call__", driver)
    monkeypatch.setattr(Exporter, "verify", lambda self, path: None)
    output = tmp_path / "run"
    policies = {
        spec.id: ResponsesPolicy("http://127.0.0.1/responses") for spec in p.trials
    }
    result = asyncio.run(
        run(
            p,
            package=tmp_path,
            output=output,
            exporter_package=tmp_path,
            policy=policies,
        )
    )
    assert not result.ok and result.trace_paths == (output / "0001.json",)
    (trace,) = result.traces()
    summary = trace.summary()
    assert summary["evaluation"]["transport"] == "incremental-sse"
    assert summary["evaluation"]["baseline_comparable"] is False
    assert summary["accounting"]["held_requests"] == 1
    assert summary["accounting"]["held_tokens"] == 1_066_384
    assert not (output / "0002.json").exists()
    assert list(trace.replay())[-1].truncated and trace.turns[-1].response is None
    with pytest.raises(ValueError, match="evaluation episodes"):
        list(trace.transitions())
    if fault == "reused-id":
        assert len(calls) == 2 and delivered == [terminal(1)]
        assert trace.outcome.status == "invalid_response"
        tampered = trace.model_dump(mode="json")
        tampered["turns"][0]["response"]["usage"]["total_tokens"] = 0
        with pytest.raises(ValueError, match="receipt"):
            Trace.model_validate_json(json.dumps(tampered))
    else:
        assert trace.outcome.status == "policy_failed"
        assert len(calls) == 1 and not delivered

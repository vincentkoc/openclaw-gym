"""Drive the installed policy, Harbor's pipes and real JS with only loopback peers."""

import asyncio
import json
import os
import shutil
import subprocess
from contextvars import ContextVar
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from harbor.agents.factory import AgentFactory
from harbor.models.agent.context import AgentContext
from test_evaluation import evaluation, install_synthetic_clis, parse

from openclaw_gym.accounting import accounting
from openclaw_gym.agent import PolicyAgent
from openclaw_gym.episode import Episode, Outcome
from openclaw_gym.gateway import ResponsesPolicy
from openclaw_gym.harbor import HarborDriver
from openclaw_gym.policy import BRIDGE
from openclaw_gym.runtime import ObservedDocker
from openclaw_gym.streaming import BLOCK, FINAL, bridge, exchange

GRADE = Outcome(status="graded", rewards={"reward": 0}, reward_valid=True)


def plan():
    raw = evaluation()
    raw["evaluation"]["transport"] = "incremental-sse"
    return parse(raw)


def test_incremental_plans_cannot_use_the_trainer_or_a_buffered_policy():
    from openclaw_gym.episode import prepare_request

    p = plan()
    driver = MagicMock()
    env = Episode(p, p.trials[0], driver)
    with pytest.raises(ValueError, match="gateway rollout"):
        asyncio.run(env.reset())
    with pytest.raises(ValueError, match="Responses gateway"):
        asyncio.run(env.rollout(MagicMock()))
    driver.assert_not_called()
    request = {
        "model": "test-model",
        "reasoning": {"effort": "medium"},
        "stream": False,
    }
    assert prepare_request(p, request, 0, 0) == "invalid_request"


def terminal(i, **changes):
    response = {
        "status": "completed",
        "id": f"resp_{i}",
        "model": "snapshot",
        "usage": {"input_tokens": 3, "output_tokens": 7, "total_tokens": 10},
        "output": [],
        "service_tier": "fast",
        **changes,
    }
    data = json.dumps({"type": "response.completed", "response": response})
    return f"event: response.completed\r\ndata: {data}\r\n\r\ndata: [DONE]\n\n".encode()


def delta(i):
    return (
        f": turn {i}\r\n\r\n"
        "id: 0\r\nevent: response.output_text.delta\r\n"
        'data: {"type":"response.output_text.delta",\r\ndata: "delta":"🦊東京"}\r\n\r\n'
    ).encode()


def prefix(i):
    return (
        delta(i)
        + (
            'data: {"type":"response.function_call_arguments.delta","delta":"{"}\n\n'
            'data: {"type":"response.custom_tool_call_input.delta","delta":"λ"}\n\n'
            'data: {"type":"response.reasoning_summary_text.delta","delta":"…"}\n\n'
        ).encode()
    )


async def receive_request(reader, writer):
    headers = await reader.readuntil(b"\r\n\r\n")
    length = int(headers.lower().split(b"content-length: ")[1].split(b"\r\n")[0])
    request = json.loads(await reader.readexactly(length))
    assert request["stream"] and request["service_tier"] == "priority"
    assert request["max_output_tokens"] == 16384 and request["store"] is False
    writer.write(
        b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n"
    )
    return int(request["input"])


def local_episode(tmp_path, monkeypatch, *, turns=1, disconnect=False, observer=None):
    """Replace image staging and compose launch. Keep the bridge and collector real."""
    p = plan()
    driver = HarborDriver(p, p.trials[0], tmp_path / "unused", tmp_path)
    agent = AgentFactory.create_agent_from_config(
        driver.config().agent, logs_dir=tmp_path
    )
    assert isinstance(agent, PolicyAgent)
    agent.plan, agent.private = p, tmp_path / "host"
    agent.private.mkdir()
    agent.uid, agent.gid = os.geteuid(), os.getegid()
    agent.workspace_writable = True
    agent.node = subprocess.check_output(
        ["node", "-p", "process.versions.node"], text=True
    ).strip()
    agent.npm, agent.node_prefix, agent.package_root = "11.19.1", "", "openclaw"
    workers = []

    async def stage(env, path, dest):
        assert dest.endswith("job.json")
        job = json.loads(path.read_bytes())
        job.update(logs=str(tmp_path / "logs"), nodeVersion=agent.node)
        install_synthetic_clis(tmp_path, job, "complete")
        target = tmp_path / "job.json"
        target.touch(mode=0o600)
        target.write_text(json.dumps(job))

    monkeypatch.setattr(agent, "_upload", stage)

    class Local(ObservedDocker):
        def __init__(self):
            self._output_callbacks = ContextVar("output", default=())
            self.environment_dir = tmp_path
            self.session_id = "local"

        async def exec(self, command, cwd=None, env=None, timeout_sec=None, user=None):
            assert "bridge.mjs" in command
            return await self._run_docker_compose_command(
                ["exec", "main", command],
                check=False,
                on_output=self._output_callback(),
            )

        async def download_file(self, source_path, target_path):
            assert bridge.get() is None
            shutil.copyfile(tmp_path / Path(source_path).name, target_path)

    runtime = SimpleNamespace(
        compose=["fixture"], supports_compose_project_directory=False
    )
    monkeypatch.setattr(Local, "runtime", lambda: runtime)
    monkeypatch.setattr(Local, "_docker_compose_paths", [])
    monkeypatch.setattr(Local, "_compose_env_vars", lambda self, **kwargs: {})
    spawn = asyncio.create_subprocess_exec

    async def launch(*args, **options):
        assert args[:6] == ("fixture", "--project-name", "local", "exec", "-T", "main")
        assert options["stdin"] == asyncio.subprocess.PIPE
        env = {
            "PATH": os.environ["PATH"],
            "HOME": str(tmp_path),
            "TEST_STREAM_TURNS": str(turns),
            "TEST_EXPORT_STATUS": "complete",
        }
        if disconnect:
            env["TEST_DISCONNECT"] = "yes"
        if observer:
            env["TEST_OBSERVER"] = observer
            env["TEST_NOTIFY_AT"] = str(len(delta(1)))
        options["env"] = env
        child = await spawn("node", BRIDGE, tmp_path, tmp_path / "openclaw", **options)
        workers.append(child)
        return child

    monkeypatch.setattr(asyncio, "create_subprocess_exec", launch)

    async def run(decide):
        agent.decide = decide
        await agent.run("fixture", Local(), AgentContext())
        return GRADE

    return Episode(p, driver.spec, run), workers


def test_js_consumes_each_raw_delta_before_upstream_completes(tmp_path, monkeypatch):
    observed = []
    received = {1: asyncio.Event(), 2: asyncio.Event()}

    def completion(i):
        return (
            terminal(i)
            if i == 1
            else terminal(
                i, output=[{"type": "custom_tool_call", "input": "x" * BLOCK}]
            )
        )

    async def notify(reader, writer):
        head = await reader.readuntil(b"\r\n\r\n")
        i = int(head.split(b" ")[1][1:])
        received[i].set()
        writer.write(b"HTTP/1.1 204 No Content\r\nConnection: close\r\n\r\n")
        await writer.drain()
        writer.close()
        await writer.wait_closed()

    async def serve(reader, writer):
        try:
            i = await receive_request(reader, writer)
            data = delta(i)
            split = data.index("🦊".encode()) + 2
            writer.write(data[:split])
            await writer.drain()
            await asyncio.sleep(0)
            writer.write(data[split:])
            await writer.drain()
            # The terminal bytes do not exist until the CLI's fetch body got the delta.
            path = tmp_path / f"received-{i}"
            await asyncio.wait_for(received[i].wait(), 4)
            assert path.read_bytes() == data
            observed.append(i)
            writer.write(prefix(i)[len(data) :] + completion(i))
            await writer.drain()
        finally:
            writer.close()
            await writer.wait_closed()

    async def exercise():
        async with (
            await asyncio.start_server(serve, "127.0.0.1", 0) as server,
            await asyncio.start_server(notify, "127.0.0.1", 0) as observer,
        ):
            address = f"http://127.0.0.1:{observer.sockets[0].getsockname()[1]}"
            episode, workers = local_episode(
                tmp_path, monkeypatch, turns=2, observer=address
            )
            port = server.sockets[0].getsockname()[1]
            policy = ResponsesPolicy(f"http://127.0.0.1:{port}/responses")
            end = await asyncio.wait_for(episode.rollout(policy), 12)
            return episode, workers, end

    episode, workers, end = asyncio.run(exercise())
    assert observed == [1, 2]
    assert end.terminated and end.reward == 0
    assert [t.response["id"] for t in episode.turns if t.response] == [
        "resp_1",
        "resp_2",
    ]
    for i in observed:
        assert (tmp_path / f"received-{i}").read_bytes() == prefix(i) + completion(i)
    assert accounting(episode.plan, episode.turns)["held_requests"] == 0
    assert len(workers) == 1 and workers[0].returncode == 0
    assert not list(tmp_path.glob("request-*.json")) and not list(
        tmp_path.glob("reply-*")
    )


@pytest.mark.parametrize(
    "fault", ["cancel", "disconnect", "bad-usage", "over-budget", "duplicate"]
)
def test_interruption_holds_the_turn_and_cleans_up_both_peers(
    tmp_path, monkeypatch, fault
):
    episode, workers = local_episode(
        tmp_path, monkeypatch, disconnect=fault == "disconnect"
    )
    started, closed = asyncio.Event(), asyncio.Event()

    async def serve(reader, writer):
        try:
            await receive_request(reader, writer)
            started.set()
            if fault != "cancel":
                writer.write(prefix(1))
            if fault in ("disconnect", "cancel"):
                await writer.drain()
                assert not await reader.read(1)
            elif fault == "bad-usage":
                writer.write(
                    terminal(
                        1,
                        usage={
                            "input_tokens": 4,
                            "output_tokens": 1,
                            "total_tokens": 2,
                        },
                    )
                )
            elif fault == "over-budget":
                writer.write(
                    terminal(1, usage={"input_tokens": 4, "output_tokens": 16385})
                )
            else:
                writer.write(terminal(1) + terminal(1))
        finally:
            writer.close()
            await writer.wait_closed()
            closed.set()

    async def exercise():
        async with await asyncio.start_server(serve, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            policy = ResponsesPolicy(f"http://127.0.0.1:{port}/responses")
            async with asyncio.timeout(10):
                run = asyncio.create_task(episode.rollout(policy))
                await started.wait()
                if fault == "cancel":
                    run.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await run
                else:
                    end = await run
                    assert end.truncated and end.reward is None
                await closed.wait()
        assert not [
            t
            for t in asyncio.all_tasks()
            if t is not asyncio.current_task() and not t.done()
        ]

    asyncio.run(exercise())
    assert len(workers) == 1 and workers[0].returncode is not None
    assert workers[0].stdin.is_closing()
    assert episode.outcome and episode.outcome.status == {
        "cancel": "cancelled",
        "disconnect": "agent_failed",
        "over-budget": "budget_exhausted",
    }.get(fault, "policy_failed")
    assert len(episode.turns) == 1 and episode.turns[0].response is None
    assert accounting(episode.plan, episode.turns)["held_tokens"] == 1_066_384
    assert not list(tmp_path.glob("request-*.json")) and not list(
        tmp_path.glob("reply-*")
    )
    received = tmp_path / "received-1"
    if received.exists():
        assert b"response.completed" not in received.read_bytes()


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

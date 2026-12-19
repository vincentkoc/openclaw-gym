"""Exercise the JS bridge and Harbor pipes against loopback peers."""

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

from openclaw_gym.accounting import accounting
from openclaw_gym.agent import PolicyAgent
from openclaw_gym.episode import Episode, Outcome
from openclaw_gym.gateway import ResponsesPolicy
from openclaw_gym.harbor import HarborDriver
from openclaw_gym.policy import BRIDGE
from openclaw_gym.runtime import ObservedDocker
from openclaw_gym.streaming import BLOCK, bridge

from .fixtures import (
    delta,
    evaluation,
    install_synthetic_clis,
    parse,
    prefix,
    terminal,
)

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


async def receive_request(reader, writer, *, failure=False):
    headers = await reader.readuntil(b"\r\n\r\n")
    length = int(headers.lower().split(b"content-length: ")[1].split(b"\r\n")[0])
    request = json.loads(await reader.readexactly(length))
    assert request["stream"] and request["service_tier"] == "priority"
    assert request["max_output_tokens"] == 16384 and request["store"] is False
    if failure:
        writer.write(b"HTTP/1.1 503 Unavailable\r\nConnection: close\r\n\r\nprivate")
    else:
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
    "fault", ["cancel", "disconnect", "bad-usage", "over-budget", "duplicate", "http"]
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
            await receive_request(reader, writer, failure=fault == "http")
            started.set()
            if fault == "http":
                return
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
    if fault == "http":
        assert episode.outcome.error_type == "UncertainResponse"
        assert episode.outcome.gateway_http_status == 503
        assert "private" not in episode.outcome.model_dump_json()
    assert len(episode.turns) == 1 and episode.turns[0].response is None
    assert accounting(episode.plan, episode.turns)["held_tokens"] == 1_066_384
    assert not list(tmp_path.glob("request-*.json")) and not list(
        tmp_path.glob("reply-*")
    )
    received = tmp_path / "received-1"
    if received.exists():
        assert b"response.completed" not in received.read_bytes()

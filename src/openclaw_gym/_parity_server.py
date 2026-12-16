"""Local Responses peer for the native evaluation fixture."""

import json
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, HTTPServer
from secrets import token_hex
from threading import Condition, Thread
from time import monotonic_ns
from typing import cast

from openclaw_gym.episode import Payload
from openclaw_gym.manifest import REFERENCE_LIMITS
from openclaw_gym.policy import as_stream
from openclaw_gym.runtime import ComposeAck, compose_observer
from openclaw_gym.trace import Trace

MODEL = "gpt-5.4"  # Local routing label only.
ACK_TIMEOUT = 30


def reply(request: Payload, challenge: str, turn: int, truncated: bool) -> Payload:
    if (
        request["model"] != MODEL
        or request["stream"] is not True
        or request["store"] is not False
        or request["service_tier"] != "priority"
        or request["reasoning"]["effort"] != "medium"
        or request["max_output_tokens"] != REFERENCE_LIMITS.output_tokens_per_request
        or not 1 <= turn <= (1 if truncated else 3)
    ):
        raise ValueError("unexpected fixture request")
    if turn > 1:
        output = next(
            (
                i
                for i in reversed(request["input"])
                if i.get("type") == "function_call_output"
            ),
            {},
        )
        expected = "call_read" if turn == 2 else "call_write"
        if output.get("call_id") != expected or not output.get("output"):
            raise ValueError("wrong tool result")
        if turn == 2:
            text = output["output"]
            if isinstance(text, list):
                text = "\n".join(item.get("text", "") for item in text)
            if challenge not in text.splitlines():
                raise ValueError("read did not return the fixture challenge")
    item: Payload
    if truncated or turn == 3:
        item = {
            "type": "message",
            "id": "msg_" + token_hex(8),
            "role": "assistant",
            "content": [{"type": "output_text", "text": "Done ✓", "annotations": []}],
        }
    else:
        name = "read" if turn == 1 else "write"
        tools = list(request.get("tools", []))
        for entry in request["input"]:
            if entry.get("type") == "additional_tools":
                tools.extend(entry["tools"])
        if not any(tool.get("name") == name for tool in tools):
            raise ValueError("missing native tool")
        args = (
            {"path": "challenge.txt"}
            if turn == 1
            else {"path": "out/proof.txt", "content": challenge + "\n"}
        )
        item = {
            "type": "function_call",
            "id": "fc_" + name,
            "call_id": "call_" + name,
            "name": name,
            "arguments": json.dumps(args),
        }
    return {
        "id": "resp_" + token_hex(12),
        "object": "response",
        "status": "completed",
        "model": MODEL,
        "service_tier": "fast",
        "output": [dict(item, status="completed")],
        "usage": {
            "input_tokens": 100,
            "output_tokens": 20,
            "total_tokens": 120,
            "input_tokens_details": {"cached_tokens": 0},
        },
    }


def split_wire(response: Payload, truncated: bool) -> tuple[bytes, bytes, bytes]:
    """Only the fake upstream encodes replies. Preserve raw UTF-8 for the relay."""
    wire = as_stream(response).replace(b"\\u2713", "✓".encode())
    kind = (
        b"output_text"
        if response["output"][0]["type"] == "message"
        else b"function_call_arguments"
    )
    start = wire.index(b"event: response." + kind + b".delta\n")
    end = wire.index(b"\n\n", start) + 2
    if truncated:
        # End clean HTTP inside an unfinished terminal SSE record.
        marker = b"event: response.completed\ndata: {"
        wire = wire[: wire.index(marker, end) + len(marker)]
    return wire[:start], wire[start:end], wire[end:]


@dataclass(frozen=True)
class Delivery:
    response_id: str
    event: str
    split_ns: int
    delta_ack: ComposeAck
    release_ns: int


class _Responses(HTTPServer):
    def __init__(self, challenge: str, truncated: bool):
        super().__init__(("127.0.0.1", 0), _Handler)
        self.url = f"http://127.0.0.1:{self.server_port}/v1/responses"
        self.challenge, self.truncated = challenge, truncated
        self.responses: list[Payload] = []
        self.error: Exception | None = None
        self.deliveries: list[Delivery] = []
        self._acks: list[ComposeAck] = []
        self._changed = Condition()
        self._stopping = False

    def observe(self, ack: ComposeAck) -> None:
        with self._changed:
            self._acks.append(ack)
            self._changed.notify()

    def shutdown(self) -> None:
        with self._changed:
            self._stopping = True
            self._changed.notify()
        super().shutdown()

    def wait_for_delta(self, turn: int, part: int, delta: bytes, split_ns: int) -> None:
        # Nothing after this record has been sent. Earlier blocks and a
        # preceding turn's final acknowledgement cannot open this gate.
        digest = sha256(delta).hexdigest()

        def ready() -> bool:
            if self._stopping:
                raise InterruptedError("fixture stopped while awaiting a delta")
            if not self._acks:
                return False
            ack = self._acks[-1]
            return (
                (ack.turn, ack.part, ack.sha256) == (turn, part, digest)
                and not ack.final
                and ack.observed_ns > split_ns
            )

        with self._changed:
            if not self._changed.wait_for(ready, ACK_TIMEOUT):
                raise TimeoutError(
                    "no Compose Node acknowledgement for the split delta"
                )
            self.deliveries.append(
                Delivery(
                    self.responses[turn - 1]["id"],
                    delta.partition(b"\n")[0].removeprefix(b"event: ").decode(),
                    split_ns,
                    self._acks[-1],
                    monotonic_ns(),
                )
            )

    def evidence(self, trace: Trace) -> Payload:
        if self.error:
            raise RuntimeError("loopback fixture failed") from self.error
        count = 1 if self.truncated else 3
        if (
            len(self.responses) != count
            or len(trace.turns) != count
            or len(self.deliveries) != count
        ):
            raise ValueError("missing causal split-delta delivery")
        agent = trace.environments[0]
        pid = self.deliveries[0].delta_ack.compose_pid
        if pid <= 0 or any(
            (a.project, a.container_id, a.compose_pid)
            != (agent.project, agent.container_id, pid)
            for a in self._acks
        ):
            raise ValueError("acknowledgement outside the trial's agent exec")
        finals = [a for a in self._acks if a.final]
        if self.truncated:
            if finals or trace.turns[0].response is not None:
                raise ValueError("terminal delivery on a truncated stream")
        elif (
            [a.turn for a in finals] != [1, 2, 3]
            or [t.response for t in trace.turns] != self.responses
            or any(
                d.release_ns >= a.observed_ns
                for d, a in zip(self.deliveries, finals, strict=True)
            )
        ):
            raise ValueError("missing or mismatched acknowledged response")
        return {
            "deliveries": [asdict(d) for d in self.deliveries],
            "final_acks": [asdict(a) for a in finals],
        }


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    timeout = 30

    def log_message(self, format: str, *args: object) -> None:
        pass

    def chunk(self, data: bytes) -> None:
        self.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")

    def do_POST(self) -> None:
        server = cast(_Responses, self.server)
        self.close_connection = True
        try:
            size = int(self.headers["Content-Length"])
            if (
                server.error
                or self.path != "/v1/responses"
                or "Authorization" in self.headers
                or not 0 < size <= 16 * 1024 * 1024
            ):
                raise ValueError("unexpected fixture HTTP request")
            turn = len(server.responses) + 1
            response = reply(
                json.loads(self.rfile.read(size)),
                server.challenge,
                turn,
                server.truncated,
            )
            server.responses.append(response)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.send_header("Connection", "close")
            self.end_headers()
            prefix, delta, tail = split_wire(response, server.truncated)
            marker = "✓".encode() if "✓".encode() in delta else b"{"
            cut = delta.index(marker, delta.index(b'"delta": ')) + 1
            self.chunk(prefix + delta[:cut])
            split_ns = monotonic_ns()
            self.chunk(delta[cut:])
            server.wait_for_delta(turn, prefix.count(b"\n\n") + 1, delta, split_ns)
            self.chunk(tail)
            self.chunk(b"")
        except (ValueError, OSError, LookupError, TypeError, AttributeError) as exc:
            server.error = server.error or exc


@contextmanager
def serve(challenge: str, truncated: bool) -> Generator[_Responses]:
    with _Responses(challenge, truncated) as server:
        worker = Thread(target=server.serve_forever, args=(0.05,))
        worker.start()
        token = compose_observer.set(server.observe)
        try:
            yield server
        finally:
            compose_observer.reset(token)
            server.shutdown()
            worker.join()

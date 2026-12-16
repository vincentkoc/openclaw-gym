"""One outstanding, acknowledged response block on the evaluation bridge's stdin."""

import asyncio
import re
import struct
from collections.abc import Callable, Coroutine, Generator
from contextlib import contextmanager
from contextvars import ContextVar
from hashlib import sha256
from typing import Any

from openclaw_gym.episode import Send

type Respond = Callable[[int, Send], Coroutine[Any, Any, None]]
type ObserveAck = Callable[[int, int, bool, str], None]
BLOCK = 64 * 1024
FINAL = 1 << 31

# Scope the extra pipe to the one exec that runs the bridge. Nested Harbor
# transfers during request handling must keep their normal stdin and stdout.
bridge: ContextVar[Respond | None] = ContextVar("evaluation_bridge", default=None)


@contextmanager
def replies(respond: Respond | None) -> Generator[None]:
    token = bridge.set(respond)
    try:
        yield
    finally:
        bridge.reset(token)


async def exchange(
    reader: asyncio.StreamReader,
    writer: asyncio.StreamWriter,
    respond: Respond,
    *,
    on_ack: ObserveAck | None = None,
) -> None:
    """Read controls even while a provider is stalled or the consumer is slow."""
    turn = part = 0
    last = False
    ack: asyncio.Future[None] | None = None
    active: asyncio.Task[None] | None = None

    async def send(data: bytes, final: bool) -> None:
        nonlocal part, last, ack
        if not data or last or (ack and not ack.done()):
            raise RuntimeError("invalid bridge write")
        for offset in range(0, len(data), BLOCK):
            chunk = data[offset : offset + BLOCK]
            last = final and offset + len(chunk) == len(data)
            part += 1
            ack = asyncio.get_running_loop().create_future()
            size = len(chunk) | (FINAL if last else 0)
            writer.write(struct.pack(">III", turn, part, size) + chunk)
            await writer.drain()
            await ack
            if on_ack is not None:
                # Only the matching control line below can resolve this block.
                on_ack(turn, part, last, sha256(chunk).hexdigest())

    try:
        async with asyncio.TaskGroup() as group:
            while line := await reader.readline():
                if not line.startswith(b"gym-"):
                    continue  # Compose diagnostics, never part of the protocol.
                if match := re.fullmatch(rb"gym-request (\d+)\n", line):
                    if active or int(match[1]) != turn + 1:
                        raise RuntimeError("out-of-order bridge request")
                    turn += 1
                    part, last, ack = 0, False, None
                    active = group.create_task(respond(turn, send))
                elif line == f"gym-ack {turn} {part}\n".encode():
                    if not active or not ack or ack.done():
                        raise RuntimeError("unexpected bridge acknowledgement")
                    ack.set_result(None)
                    if last:
                        await active
                        active = None
                else:
                    raise RuntimeError("cancelled or invalid bridge exchange")
            if active:
                raise RuntimeError("bridge closed during a response")
    except ExceptionGroup as exc:
        raise RuntimeError("evaluation stream failed") from exc
    finally:
        writer.close()

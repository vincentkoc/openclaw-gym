"""An opt-in host policy for a trainer or budgeted Responses gateway."""

import json
from codecs import BOM_UTF8
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import aclosing, asynccontextmanager

import httpx

from openclaw_gym.accounting import Usage
from openclaw_gym.episode import Payload, Send


async def _completed(lines: AsyncIterator[str]) -> Payload:
    data = []
    response = None
    async for line in lines:
        if line.startswith("data:"):
            data.append(line[5:].removeprefix(" "))
        elif not line and data:
            raw = "\n".join(data)
            data.clear()
            if raw == "[DONE]":
                continue
            event = json.loads(raw)
            if not isinstance(event, dict):
                raise ValueError("expected a Responses event")
            if event.get("type") in {
                "response.completed",
                "response.incomplete",
                "response.failed",
            }:
                if response is not None or not isinstance(event.get("response"), dict):
                    raise ValueError("invalid terminal event")
                response = event["response"]
                if event["type"] != "response." + str(response.get("status")):
                    raise ValueError("inconsistent terminal event")
            elif event.get("type") == "error":
                raise ValueError("gateway stream failed")
    if data or response is None:
        raise ValueError("missing or truncated terminal event")
    return response


class UncertainResponse(ValueError):
    """The gateway did not deliver a complete, attributable usage receipt."""


# Bound both an unfinished SSE record and the withheld completion/trailer.
MAX_EVENT_BYTES = 8 * 1024 * 1024


async def _records(chunks: AsyncIterator[bytes]) -> AsyncGenerator[bytes]:
    """Frame on SSE blank lines without normalizing UTF-8, CRLF or comments."""
    record = bytearray()
    line_size = 0
    previous_cr = False
    async for chunk in chunks:
        if not chunk:
            continue
        # A bare CR is a complete delimiter. If the next read supplies the
        # LF of a split CRLF, preserve that byte without counting a new line.
        if previous_cr and chunk.startswith(b"\n"):
            if record:
                record.extend(b"\n")
            else:
                yield b"\n"
            chunk = chunk[1:]
        previous_cr = chunk.endswith(b"\r")
        for line in chunk.splitlines(keepends=True):
            if len(record) + len(line) > MAX_EVENT_BYTES:
                raise UncertainResponse("SSE event too large")
            record.extend(line)
            if line.endswith((b"\n", b"\r")):
                if not line_size and line in (b"\n", b"\r", b"\r\n"):
                    yield bytes(record)
                    record.clear()
                line_size = 0
            else:
                line_size += len(line)
    if record:
        raise UncertainResponse("truncated SSE event")


def _event(record: bytes) -> Payload | None:
    data = []
    name = ""
    # Inspect a UTF-8 signature without stripping it from the forwarded bytes.
    for raw in record.removeprefix(BOM_UTF8).splitlines():
        field, _, value = raw.decode("utf-8").partition(":")
        if field == "event":
            name = value.removeprefix(" ")
        elif field == "data":
            data.append(value.removeprefix(" "))
    if not data:
        if name:
            raise UncertainResponse("missing SSE event data")
        return None
    payload = "\n".join(data)
    if payload == "[DONE]" and name in ("", "message"):
        return {"type": "[DONE]"}
    event = json.loads(payload)
    if (
        not isinstance(event, dict)
        or not isinstance(event.get("type"), str)
        or not event["type"]
    ):
        raise UncertainResponse("expected a typed Responses event")
    if name and name != "message" and name != event["type"]:
        raise UncertainResponse("conflicting SSE event type")
    return event


async def _relay(records: AsyncIterator[bytes], send: Send) -> tuple[Payload, bytes]:
    response = None
    tail = bytearray()
    done = False
    identity = None
    async for record in records:
        event = _event(record)
        if event is not None:
            kind = event["type"]
            parent = event.get("response")
            if kind == "response.created" and (
                identity or not isinstance(parent, dict) or not parent.get("id")
            ):
                raise UncertainResponse("invalid response identity")
            for key in (
                event.get("response_id"),
                parent.get("id") if isinstance(parent, dict) else None,
            ):
                if key is not None:
                    if (
                        not isinstance(key, str)
                        or not key.strip()
                        or identity not in (None, key)
                    ):
                        raise UncertainResponse("mismatched response identity")
                    identity = key
            if kind == "[DONE]" and response is not None and not done:
                done = True
            elif response is not None or kind in (
                "error",
                "response.error",
                "response.failed",
                "response.incomplete",
                "response.cancelled",
                "[DONE]",
            ):
                raise UncertainResponse("unexpected or failed Responses event")
            elif kind == "response.completed":
                response = stream_receipt(parent)
        if response is None:
            await send(record, False)
        else:
            if len(tail) + len(record) > MAX_EVENT_BYTES:
                raise UncertainResponse("SSE trailer too large")
            tail.extend(record)
    if response is None:
        raise UncertainResponse("missing completion")
    return response, bytes(tail)


def _receipt(response: object) -> Payload:
    if (
        not isinstance(response, dict)
        or response.get("status") != "completed"
        or not all(
            isinstance(response.get(key), str) and response[key].strip()
            for key in ("id", "model")
        )
        or response.get("service_tier") not in ("default", "priority", "fast", "flex")
        or Usage.observed(response).total is None
    ):
        raise UncertainResponse("missing or inconsistent gateway receipt")
    return response


def stream_receipt(response: object) -> Payload:
    reply = _receipt(response)
    details = reply["usage"].get("input_tokens_details")
    if details is not None and (
        not isinstance(details, dict)
        or ("cached_tokens" in details and Usage.observed(reply).cached is None)
    ):
        raise UncertainResponse("inconsistent cached usage")
    return reply


class ResponsesPolicy:
    """One host HTTP request per action. Never retry a potentially billed request."""

    def __init__(self, endpoint: str, token: str | None = None):
        try:
            url = httpx.URL(endpoint)
        except httpx.InvalidURL:
            raise ValueError("invalid Responses URL") from None
        if (
            not url.host
            or url.userinfo
            or url.query
            or url.fragment
            or url.path not in ("/responses", "/v1/responses")
            or not (
                url.scheme == "https"
                or (url.scheme == "http" and url.host in ("127.0.0.1", "::1"))
            )
        ):
            raise ValueError(
                "use an HTTPS or loopback HTTP Responses URL without credentials or query parameters"
            )
        self._url = url
        self._token = token

    @asynccontextmanager
    async def _request(self, observation: Payload) -> AsyncGenerator[httpx.Response]:
        headers = {
            "Accept": "text/event-stream"
            if observation.get("stream")
            else "application/json"
        }
        if self._token:
            headers["Authorization"] = "Bearer " + self._token
        # Honor the full native body, including inline additional_tools. Keep
        # host auth out of both the recorded observation and the task process.
        async with (
            httpx.AsyncClient(
                trust_env=False, follow_redirects=False, timeout=None
            ) as client,
            client.stream(
                "POST", self._url, headers=headers, json={**observation, "store": False}
            ) as result,
        ):
            result.raise_for_status()
            yield result

    async def stream(self, observation: Payload, send: Send) -> tuple[Payload, bytes]:
        if observation.get("stream") is not True:
            raise UncertainResponse("incremental evaluation requires stream=true")
        try:
            async with self._request(observation) as result:
                if _content_type(result) != "text/event-stream":
                    raise UncertainResponse("expected an SSE gateway response")
                async with aclosing(_records(result.aiter_bytes())) as records:
                    return await _relay(records, send)
        except httpx.HTTPError as exc:
            raise UncertainResponse("gateway stream interrupted") from exc

    async def __call__(self, observation: Payload) -> Payload:
        async with self._request(observation) as result:
            content_type = _content_type(result)
            if content_type == "text/event-stream":
                return _receipt(await _completed(result.aiter_lines()))
            if content_type == "application/json":
                return _receipt(json.loads(await result.aread()))
            raise ValueError("unexpected gateway response format")


def _content_type(result: httpx.Response) -> str:
    return result.headers.get("content-type", "").split(";")[0].strip().lower()

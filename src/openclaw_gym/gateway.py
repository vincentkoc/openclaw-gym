"""An opt-in host policy for a trainer or budgeted Responses gateway."""

import json
from collections.abc import AsyncIterator

import httpx

from openclaw_gym.accounting import Usage
from openclaw_gym.episode import Payload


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

    async def __call__(self, observation: Payload) -> Payload:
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
            content_type = (
                result.headers.get("content-type", "").split(";")[0].strip().lower()
            )
            if content_type == "text/event-stream":
                return _receipt(await _completed(result.aiter_lines()))
            if content_type == "application/json":
                return _receipt(json.loads(await result.aread()))
            raise ValueError("unexpected gateway response format")

"""The text and function-call subset understood by Prime's Chat renderer."""

from typing import Any

import verifiers.v1 as vf
from verifiers.v1.clients.train import tool_to_wire
from verifiers.v1.dialects import ChatDialect, ResponsesDialect
from verifiers.v1.dialects.chat import message_to_wire

Body = dict[str, Any]


def _text(value: object) -> bool:
    return isinstance(value, str) or (
        isinstance(value, list)
        and all(
            part.get("type") in ("input_text", "output_text")
            and isinstance(part.get("text"), str)
            for part in value
        )
    )


def chat_request(ctx: vf.ModelContext, request: Body) -> Body:
    # Never strip opaque reasoning, media, provider tools or a requested tier
    # to make a native turn fit a renderer that cannot express it.
    if request.keys() - {
        "model",
        "input",
        "instructions",
        "tools",
        "stream",
        "store",
        "max_output_tokens",
    }:
        raise vf.HarnessError("unsupported Responses options for Chat training")

    history, tools = [], []
    for item in request["input"]:
        match item:
            case {"type": "additional_tools", "tools": declarations}:
                tools.extend(declarations)
                continue
            case {"role": "system" | "user" | "assistant", "content": content} if (
                _text(content) and item.get("type", "message") == "message"
            ):
                pass
            case {
                "type": "function_call",
                "call_id": str(),
                "name": str(),
                "arguments": str(),
            } if not item.get("namespace"):
                pass
            case {
                "type": "function_call_output",
                "call_id": str(),
                "output": output,
            } if _text(output):
                pass
            case _:
                raise vf.HarnessError("expected native text and function calls only")
        history.append(item)
    tools.extend(request.get("tools", []))
    if any(
        t.get("type") != "function"
        or t.keys() - {"type", "name", "parameters", "description", "strict"}
        for t in tools
    ):
        raise vf.HarnessError("expected only unnamespaced function tools")

    parsed = ResponsesDialect().parse_request(
        {**request, "input": history, "tools": tools}
    )
    messages = [message_to_wire(m) for m in parsed.messages]
    for message in messages:
        # Responses keeps the original assistant items in provider_state.
        # They are already represented as text and calls in this dialect.
        message.pop("reasoning_details", None)
        # Text-only templates concatenate role and content as strings. Native
        # OpenClaw sends text parts even for ordinary system and user messages.
        if isinstance(parts := message.get("content"), list):
            message["content"] = "".join(part["text"] for part in parts)
    body: Body = {
        "model": request["model"],
        "messages": messages,
        "max_tokens": request["max_output_tokens"],
        "stream": False,
        "store": False,
    }
    if parsed.tools:
        body["tools"] = [tool_to_wire(tool) for tool in parsed.tools]
    effective = ChatDialect().apply_overrides(body, ctx.model, ctx.sampling)
    if (
        any(
            effective.get(k) != body.get(k)
            for k in (
                *body,
                "tools",
                "reasoning_effort",
                "reasoning",
                "service_tier",
                "max_output_tokens",
            )
        )
        or effective.get("n", 1) != 1
    ):
        raise vf.HarnessError("Chat overrides conflict with the training plan")
    return body


def responses_action(reply: Body) -> Body:
    """Return one completed action. Sample tokens stay on the Verifiers trace."""
    choices = reply.get("choices") or []
    if len(choices) != 1 or reply.get("id") == "vf-intercept":
        raise vf.HarnessError("expected one attributable Chat completion")
    choice = choices[0]
    message = choice["message"]
    calls = message.get("tool_calls") or []
    content = message.get("content")
    if (
        choice.get("finish_reason") != ("tool_calls" if calls else "stop")
        or message.get("role") != "assistant"
        or any(
            v for k, v in message.items() if k not in {"role", "tool_calls", "content"}
        )
        or (content is not None and not isinstance(content, str))
        or not (content or calls)
    ):
        raise vf.HarnessError("expected completed assistant text or function calls")

    output: list[Body] = []
    if content:
        output.append(
            {
                "type": "message",
                "id": f"msg_{reply['id']}",
                "status": "completed",
                "role": "assistant",
                "content": [
                    {"type": "output_text", "text": content, "annotations": []}
                ],
            }
        )
    for idx, call in enumerate(calls):
        function = call.get("function") or {}
        if (
            call.get("type") != "function"
            or not call.get("id")
            or not function.get("name")
            or function.get("namespace")
            or not isinstance(function.get("arguments"), str)
        ):
            raise vf.HarnessError("incomplete or unsupported Chat tool call")
        output.append(
            {
                "type": "function_call",
                "id": f"fc_{reply['id']}_{idx}",
                "status": "completed",
                "call_id": call["id"],
                "name": function["name"],
                "arguments": function["arguments"],
            }
        )
    usage = reply.get("usage") or {}
    names = {
        "prompt_tokens": "input_tokens",
        "prompt_tokens_details": "input_tokens_details",
        "completion_tokens": "output_tokens",
        "completion_tokens_details": "output_tokens_details",
        "total_tokens": "total_tokens",
    }
    return {
        "object": "response",
        "id": reply.get("id"),
        "created_at": reply.get("created"),
        "model": reply.get("model"),
        "status": "completed",
        "output": output,
        "usage": {dst: usage[src] for src, dst in names.items() if src in usage},
        **({"service_tier": reply["service_tier"]} if "service_tier" in reply else {}),
    }

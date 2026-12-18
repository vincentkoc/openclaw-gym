"""The native Responses wire and a deterministic policy for the practice task."""

import json
from pathlib import Path
from typing import Literal

from openclaw_gym.episode import Payload
from openclaw_gym.manifest import Manifest

PracticeTool = Literal["read", "write", "finish"]
PRACTICE_MODEL = "fruit-counter-v1"
BRIDGE = Path(__file__).with_name("bridge.mjs")
EVENTS = ".openclaw/trajectory-exports/episode/events.jsonl"


def launch(
    plan: Manifest,
    instruction: str,
    config: Payload,
    *,
    workspace_writable: bool | None = None,
) -> Payload:
    """Complete Harbor's config with an in-task Responses route and embedded harness."""
    model = plan.model.requested
    route = f"openai/{model}"
    defaults = config.setdefault("agents", {}).setdefault("defaults", {})
    job = {
        "package": plan.openclaw.model_dump(),
        "nodeVersion": plan.node_version,
        "thinking": plan.model.thinking,
        "model": route,
        "instruction": instruction,
        "config": config,
    }
    if plan.evaluation:
        if workspace_writable is None or "group:web" not in config.get("tools", {}).get(
            "deny", []
        ):
            raise ValueError("expected workspace access and Harbor web tool denial")
        if not workspace_writable:
            defaults["skipBootstrap"] = True
        # Harbor supplies the provider entry. Token reservations belong to the
        # gateway and must not become model context or generation defaults.
        return {**job, "evaluation": plan.evaluation.model_dump()}
    defaults.update(
        skipBootstrap=True,
        model={"primary": route},
        models={
            route: {"agentRuntime": {"id": "openclaw"}, "params": {"transport": "sse"}}
        },
    )
    config.setdefault("models", {}).setdefault("providers", {})["openai"] = {
        "api": "openai-responses",
        "apiKey": "local-gym",
        "models": [
            {
                "id": model,
                "name": model,
                "reasoning": plan.model.thinking != "off",
                "maxTokens": plan.limits.output_tokens_per_request,
                "contextWindow": plan.limits.input_tokens_per_request
                + plan.limits.output_tokens_per_request,
            }
        ],
    }
    return job


def as_stream(response: Payload) -> bytes:
    """Encode a trainer's completed Responses object for OpenClaw's streaming client."""
    lines = []

    def emit(kind: str, **data: object) -> None:
        event = {"type": f"response.{kind}", "sequence_number": len(lines), **data}
        lines.append(
            f"event: {event['type']}\ndata: {json.dumps(event, allow_nan=False)}\n\n"
        )

    emit(
        "created", response=dict(response, output=[], status="in_progress", usage=None)
    )
    for index, item in enumerate(response["output"]):
        start: Payload = dict(item, status="in_progress")
        if item["type"] == "function_call":
            start["arguments"] = ""
        elif item["type"] == "message":
            start["content"] = []
        emit("output_item.added", output_index=index, item=start)
        location = {"output_index": index, "item_id": item["id"]}
        if item["type"] == "function_call":
            emit("function_call_arguments.delta", **location, delta=item["arguments"])
        elif item["type"] == "message":
            for part_index, part in enumerate(item["content"]):
                refusal = part["type"] == "refusal"
                field = "refusal" if refusal else "text"
                emit(
                    "content_part.added",
                    **location,
                    content_index=part_index,
                    part={**part, field: ""},
                )
                emit(
                    "refusal.delta" if refusal else "output_text.delta",
                    **location,
                    content_index=part_index,
                    delta=part[field],
                )
        emit("output_item.done", output_index=index, item=item)
    emit("completed", response=response)
    return ("".join(lines) + "data: [DONE]\n\n").encode()


def practice(request: Payload) -> Payload:
    """Read the input through OpenClaw and decide what to write from the tool result."""
    if request.get("model") != PRACTICE_MODEL:
        raise ValueError("unexpected fixture model")
    last = request["input"][-1]
    if last.get("type") != "function_call_output":
        return practice_action("read")
    if last.get("call_id") == "call_read":
        return practice_action("write", last["output"].splitlines().count("pear"))
    if last.get("call_id") == "call_write":
        return practice_action("finish")
    raise ValueError("unexpected fixture tool reply")


def practice_action(name: PracticeTool, count: int | None = None) -> Payload:
    """Build one fixed-path tool call or the final assistant message."""
    if name == "read":
        args = {"path": "fruit.txt"}
    elif name == "write" and count is not None:
        args = {"path": "out/count.txt", "content": f"{count}\n"}
    elif name == "finish":
        args = {}
    else:
        raise ValueError("expected read, write with a count, or finish")
    return _file_action(PRACTICE_MODEL, name, args)


def _file_action(model: str, name: PracticeTool, args: Payload) -> Payload:
    """One Responses tool call or a final assistant message for the file examples."""
    item: Payload
    if name == "finish":
        item = {
            "type": "message",
            "id": "msg_finish",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "Done.", "annotations": []}],
        }
    else:
        item = {
            "type": "function_call",
            "name": name,
            "arguments": json.dumps(args),
            "id": f"fc_{name}",
            "call_id": f"call_{name}",
        }
    return {
        "id": f"resp_{name}",
        "object": "response",
        "status": "completed",
        "model": model,
        "output": [dict(item, status="completed")],
    }

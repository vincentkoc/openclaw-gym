"""Opt-in, one JSON action per local Ollama Responses request."""

import json

from jsonschema import Draft202012Validator
from referencing import Registry

from openclaw_gym.episode import Decide, Payload
from openclaw_gym.gateway import UncertainResponse

_PROTOCOL = (
    "\n\nChoose exactly one action. Return JSON only. For a tool use "
    '{"tool":"<name>","arguments":{}} with the required arguments. To end the task use '
    '{"finish":"brief final answer"}. Use the registered tools below.\n'
)


def _object(**properties: Payload) -> Payload:
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


def _unique(pairs: list[tuple[str, object]]) -> Payload:
    obj = dict(pairs)
    if len(pairs) != len(obj):
        raise UncertainResponse("ambiguous JSON action")
    return obj


def structured_request(request: Payload, allowed: tuple[str, ...]) -> Payload:
    """Keep the leading native prompt. Ollama prepends top-level instructions."""
    if (
        request.get("instructions")
        or request.get("previous_response_id")
        or request.get("additional_tools")
    ):
        raise ValueError("expected a self-contained workspace request")
    system, *history = request["input"]
    (part,) = system["content"]
    if (
        system.get("role") != "system"
        or part.get("type") != "input_text"
        or not part["text"]
        or any(
            m.get("role") == "system" or m.get("type") == "additional_tools"
            for m in history
        )
    ):
        raise ValueError("expected one leading OpenClaw system message")
    wire = dict(request)
    tools = wire.pop("tools")
    if any(t.get("type") != "function" for t in tools) or sorted(
        t["name"] for t in tools
    ) != list(allowed):
        raise ValueError("native workspace tools disagree with plan")
    choices = [
        _object(
            tool={"type": "string", "enum": [t["name"]]},
            arguments={**t["parameters"], "additionalProperties": False},
        )
        for t in tools
    ]
    choices.append(_object(finish={"type": "string", "minLength": 1}))
    schema = {"anyOf": choices}
    prompt = part["text"] + _PROTOCOL + json.dumps(tools, separators=(",", ":"))
    return {
        **wire,
        "input": [{**system, "content": [{**part, "text": prompt}]}, *history],
        "stream": False,
        "store": False,
        "temperature": 0,
        "text": {
            "format": {
                "type": "json_schema",
                "name": "decision",
                "strict": True,
                "schema": schema,
            }
        },
    }


def native_action(response: Payload, schema: Payload) -> Payload:
    """Translate one validated generation, retaining the actual ID, model, tier and usage."""
    (message,) = response["output"]
    (part,) = message["content"]
    if (
        message["type"] != "message"
        or not isinstance(message.get("id"), str)
        or not message["id"].strip()
        or message["role"] != "assistant"
        or message["status"] != "completed"
        or part["type"] != "output_text"
        or not isinstance(part["text"], str)
    ):
        raise UncertainResponse("expected one completed assistant message")
    action = json.loads(part["text"], object_pairs_hook=_unique)
    # Native tool declarations are untrusted. Never fetch external schema references.
    if not Draft202012Validator(schema, registry=Registry()).is_valid(action):
        raise UncertainResponse("generation does not match a workspace action")
    if "finish" in action:
        item = {**message, "content": [{**part, "text": action["finish"]}]}
    else:
        # Responses needs distinct tool and call IDs. Derive both from the one
        # provider response so a replay produces the same tool result linkage.
        item = {
            "type": "function_call",
            "status": "completed",
            "id": "fc_" + response["id"],
            "call_id": "call_" + response["id"],
            "name": action["tool"],
            "arguments": json.dumps(action["arguments"], allow_nan=False),
        }
    return {**response, "output": [item]}


async def decide(policy: Decide, request: Payload, allowed: tuple[str, ...]) -> Payload:
    wire = structured_request(request, allowed)
    response = await policy(wire)
    return native_action(response, wire["text"]["format"]["schema"])

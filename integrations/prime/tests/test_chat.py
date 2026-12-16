"""Unsupported Responses features must stay on the native policy route."""

import pytest
import verifiers.v1 as vf
from openclaw_gym_prime.chat import chat_request, responses_action
from test_prime import MODEL, REQUEST


@pytest.mark.parametrize(
    "overrides",
    [
        {"input": [{"type": "reasoning", "encrypted_content": "opaque"}]},
        {
            "input": [
                {
                    "role": "user",
                    "content": [{"type": "input_image", "image_url": "sample"}],
                }
            ]
        },
        {"input": [{"type": "additional_tools", "tools": [{"type": "web_search"}]}]},
        {"tools": [{"type": "function", "name": "read", "defer_loading": True}]},
        {"reasoning": {"effort": "medium"}},
        {"service_tier": "priority"},
    ],
)
def test_renderer_refuses_lossy_inputs(overrides):
    context = vf.ModelContext(
        model=MODEL,
        client=vf.TrainClientConfig(),
        sampling=vf.SamplingConfig(max_tokens=256),
    )
    with pytest.raises(vf.HarnessError):
        chat_request(context, {**REQUEST, **overrides})


@pytest.mark.parametrize(
    "settings",
    [
        {"max_tokens": 512},
        {"max_tokens": 256, "n": 2},
        {"max_tokens": 256, "reasoning_effort": "medium"},
    ],
)
def test_chat_rejects_changed_controls(settings):
    context = vf.ModelContext(
        model=MODEL,
        client=vf.TrainClientConfig(),
        sampling=vf.SamplingConfig.model_validate(settings),
    )
    with pytest.raises(vf.HarnessError):
        chat_request(context, REQUEST)


@pytest.mark.parametrize(
    "change",
    [
        {"finish_reason": "length"},
        {
            "message": {
                "role": "assistant",
                "content": "ok",
                "reasoning_content": "hidden",
            }
        },
        {
            "finish_reason": "tool_calls",
            "message": {"role": "assistant", "tool_calls": [{"type": "custom"}]},
        },
    ],
)
def test_chat_cannot_turn_an_incomplete_response_into_a_grade(change):
    choice = {
        "message": {"role": "assistant", "content": "ok"},
        "finish_reason": "stop",
        **change,
    }
    with pytest.raises(vf.HarnessError):
        responses_action({"id": "chat-reply", "choices": [choice]})

"""Exercise Prime's actual TrainClient and renderer with an offline token sampler."""

import asyncio

import verifiers.v1 as vf
from aiohttp import web
from test_prime import MODEL, environment, peers
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast


def tokenizer_fixture(path):
    words = [
        "[UNK]",
        "[END]",
        "Count",
        "the",
        "items",
        "read",
        "pears",
        "Three.",
        "<tool_call>",
        "</tool_call>",
        '{"name":"read","arguments":{}}',
        "user",
        "assistant",
        "tool",
    ]
    tokenizer = Tokenizer(
        models.WordLevel(
            dict(zip(words, range(len(words)), strict=True)), unk_token="[UNK]"
        )
    )
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    # Toy template exercises the tool schema, the user message and the tool result.
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        eos_token="[END]",
        unk_token="[UNK]",
        chat_template=(
            "{% for t in tools %}{{ t.function.name }} {% endfor %}"
            "{% for m in messages %}{{ m.role + ' ' + (m.content or '') }} {% endfor %}"
            "{% if add_generation_prompt %}assistant{% endif %}"
        ),
    )
    fast.save_pretrained(path)
    return fast


async def sample(path, tokenizer, *, repeat_id=False):
    prompts = []
    completions = []

    async def generate(request):
        body = await request.json()
        assert body["model"] == MODEL
        assert body["sampling_params"]["max_tokens"] == 256
        prompts.append(tokenizer.decode(body["token_ids"]))
        text = (
            '<tool_call> {"name":"read","arguments":{}} </tool_call>'
            if len(prompts) == 1
            else "Three."
        )
        tokens = tokenizer.encode(text, add_special_tokens=False)
        completions.append(tokens)
        # Synthetic probabilities belong to this loopback sampler only.
        scores = [{"token": f"token_id:{i}", "logprob": -0.25} for i in tokens]
        return web.json_response(
            {
                "request_id": "request-1" if repeat_id else f"request-{len(prompts)}",
                "choices": [
                    {
                        "token_ids": tokens,
                        "finish_reason": "stop",
                        "logprobs": {"content": scores},
                    }
                ],
            }
        )

    async with peers("train", generate) as (port, _, actions, _):
        env = environment(port)
        context = vf.ModelContext(
            model=MODEL,
            sampling=vf.SamplingConfig(max_tokens=256),
            client=vf.TrainClientConfig.model_validate(
                {
                    "base_url": f"http://127.0.0.1:{port}/v1",
                    "api_key_var": "UNSET_GYM_TEST_ONLY",
                    "renderer_model_name": str(path),
                    "renderer": {"name": "default", "tool_parser": "qwen3"},
                }
            ),
        )
        (task,) = list(env.taskset)
        async with asyncio.timeout(60), env.serving():
            episode = await env.run_episode(task, context)
        return episode, prompts, completions, actions


def test_prime_renders_tool_turns_and_keeps_sampled_tokens(tmp_path):
    episode, prompts, completions, actions = asyncio.run(
        sample(tmp_path, tokenizer_fixture(tmp_path))
    )
    assert episode.ok, (episode.errors, [t.errors for t in episode.traces])
    (trace,) = episode.traces
    assert trace.ok and trace.reward == 0.75 and not trace.is_dropped
    assert trace.branches and all(b.trainable for b in trace.branches)
    assert len(trace.calls) == len(actions) == 2
    assert "Count the items" in prompts[0] and "read" in prompts[0]
    assert "pears" in prompts[1]
    assert [a["id"] for a in actions] == ["request-1", "request-2"]
    call = actions[0]["output"][0]
    assert (
        call["type"] == "function_call" and call["name"] == "read" and call["call_id"]
    )
    assert actions[-1]["output"][0]["content"][0]["text"] == "Three."
    for step, ids in zip(trace.calls, completions, strict=True):
        assert step.node is not None
        node = trace.nodes[step.node]
        assert node.sampled and list(node.token_ids[node.mask]) == ids
        assert list(node.logprobs) == [-0.25] * len(ids)


def test_repeated_sampler_id_stops_before_the_second_worker_action(tmp_path):
    episode, prompts, _, actions = asyncio.run(
        sample(tmp_path, tokenizer_fixture(tmp_path), repeat_id=True)
    )
    assert len(prompts) == 2
    assert [action["id"] for action in actions] == ["request-1"]
    (trace,) = episode.traces
    assert not episode.ok and trace.is_dropped and trace.rewards.get("harbor") is None
    assert "harbor_grade" not in trace.info

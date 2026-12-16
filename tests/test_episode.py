import asyncio
from pathlib import Path

import pytest

from openclaw_gym.accounting import Usage, accounting
from openclaw_gym.episode import Episode, Outcome
from openclaw_gym.manifest import Manifest, Prices

PLAN = Manifest.model_validate_json(Path("examples/practice.json").read_bytes())
REQUEST = {
    "model": PLAN.model.requested,
    "input": [
        {"type": "additional_tools", "tools": [{"type": "function", "name": "read"}]}
    ],
    "max_output_tokens": 9000,
}
RESPONSE = {
    "model": PLAN.model.resolved,
    "status": "completed",
    "output": [{"type": "message", "content": []}],
    "usage": {
        "input_tokens": 30,
        "input_tokens_details": {"cached_tokens": 20},
        "output_tokens": 5,
        "total_tokens": 35,
    },
}
GRADE = Outcome(status="graded", rewards={"reward": 0, "aux": 2}, reward_valid=True)


@pytest.mark.parametrize("score", [0.0, 1.0])
def test_decisions_keep_native_tools_grade_and_private_snapshots(score):
    async def driver(decide):
        reply = await decide(REQUEST)
        assert reply["output"] == RESPONSE["output"]
        reply.pop("usage")
        await decide(dict(REQUEST, input=["large" * 100_000]))
        return Outcome(
            status="graded", rewards={"reward": score, "aux": -1}, reward_valid=True
        )

    async def exercise():
        async with Episode(PLAN, PLAN.trials[0], driver) as env:
            first = await env.reset()
            assert first.observation is not None
            assert first.observation["input"] == REQUEST["input"]
            assert (
                first.observation["max_output_tokens"]
                == PLAN.limits.output_tokens_per_request
            )
            first.observation["input"].clear()
            next_frame = await env.step(RESPONSE)
            assert next_frame.observation is not None
            assert len(next_frame.observation["input"][0]) == 500_000
            assert next_frame.reward == 0 and not next_frame.terminated
            end = await env.step(RESPONSE)
            assert end.info is not None
            assert end.terminated and not end.truncated and end.reward == score
            assert end.info.rewards == {"reward": score, "aux": -1}
            assert env.turns[0].usage.total == 35
            assert env.turns[0].request["input"][0]["type"] == "additional_tools"
            with pytest.raises(RuntimeError, match="pending"):
                await env.step(RESPONSE)

    asyncio.run(exercise())


def test_cancel_reset_and_exception_cleanup():
    cleanups = []

    async def driver(decide):
        try:
            await decide(REQUEST)
            await asyncio.Event().wait()
        finally:
            cleanups.append(True)

    async def exercise():
        env = Episode(PLAN, PLAN.trials[0], driver)
        await env.reset()
        await env.reset()
        assert len(env.turns) == 1 and len(cleanups) == 1
        waiting = asyncio.create_task(env.step(RESPONSE))
        await asyncio.sleep(0)
        waiting.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiting
        assert env.outcome is not None
        assert env.outcome.status == "cancelled"
        await env.close()
        assert len(cleanups) == 2

    asyncio.run(exercise())


def test_setup_failure_does_not_score_or_expose_command_output():
    async def driver(decide):
        raise OSError("private diagnostics")

    async def exercise():
        async with Episode(PLAN, PLAN.trials[0], driver) as env:
            end = await env.reset()
            assert end.info is not None
            assert end.truncated and not end.terminated and end.reward is None
            assert end.info.status == "setup_failed" and "private" not in str(end.info)
            assert env.turns == []

    asyncio.run(exercise())


def test_timeout_during_policy_wait_keeps_unanswered_request():
    cleaned = asyncio.Event()

    async def driver(decide):
        try:
            await decide(REQUEST)
        finally:
            cleaned.set()

    async def exercise():
        plan = PLAN.model_copy(
            update={"limits": PLAN.limits.model_copy(update={"episode_sec": 1})}
        )
        async with Episode(plan, plan.trials[0], driver) as env:
            await env.reset()
            await asyncio.wait_for(cleaned.wait(), 3)
            end = await env.step(RESPONSE)
            assert end.info is not None
            assert end.truncated and end.info.status == "timeout"
            assert env.turns[0].response is None

    asyncio.run(exercise())


@pytest.mark.parametrize(
    ("limit", "response", "status"),
    [
        ({"requests": 1}, RESPONSE, "budget_exhausted"),
        ({"total_tokens": 69632}, dict(RESPONSE, usage=None), "budget_exhausted"),
        ({}, dict(RESPONSE, usage={"output_tokens": 5000}), "budget_exhausted"),
        ({}, dict(RESPONSE, model="wrong"), "invalid_response"),
    ],
)
def test_invalid_or_over_budget_decision_cannot_be_promoted_by_grader(
    limit, response, status
):
    async def driver(decide):
        try:
            await decide(REQUEST)
            await decide(REQUEST)
        except RuntimeError:
            return GRADE
        raise AssertionError("second request should be rejected")

    async def exercise():
        plan = PLAN.model_copy(update={"limits": PLAN.limits.model_copy(update=limit)})
        async with Episode(plan, plan.trials[0], driver) as env:
            await env.reset()
            end = await env.step(response)
            assert end.info is not None
            assert end.truncated and not end.terminated and end.reward is None
            assert end.info.status == status and end.info.rewards == GRADE.rewards
            assert len(env.turns) == 1

    asyncio.run(exercise())


def test_partial_usage_does_not_turn_into_a_zero_or_an_invoice():
    async def driver(decide):
        await decide(REQUEST)
        await decide(REQUEST)
        return GRADE

    async def exercise():
        plan = PLAN.model_copy(
            update={"usd_per_million": Prices(input=2, cached_input=1, output=4)}
        )
        async with Episode(plan, plan.trials[0], driver) as env:
            await env.reset()
            await env.step(RESPONSE)
            report = accounting(plan, env.turns[:1])
            assert report["charged_tokens"] == 35
            assert report["observed_estimate_usd"] == pytest.approx(60 / 1_000_000)
            assert report["reservation_usd"] == pytest.approx(
                (65536 * 2 + 4096 * 4) / 1_000_000
            )
            await env.step(dict(RESPONSE, usage={"output_tokens": 3}))
            report = accounting(plan, env.turns)
            assert report["charged_tokens"] == 35 + 65536 + 4096
            assert report["tokens"] == {"input": None, "cached": None, "output": 8}
            assert report["coverage"]["input"] == 1
            assert report["invoice_usd"] is report["observed_estimate_usd"] is None

    asyncio.run(exercise())
    assert Usage.observed(dict(RESPONSE, usage={"input_tokens": True})).input is None
    assert (
        Usage.observed(
            dict(
                RESPONSE,
                usage={"input_tokens": 5, "output_tokens": 2, "total_tokens": 0},
            )
        ).total
        is None
    )

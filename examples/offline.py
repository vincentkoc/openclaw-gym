"""Try three policy decisions in memory. The tool results and grade are synthetic."""

import asyncio
import json

import openclaw_gym as gym


async def main() -> None:
    plan = gym.Manifest.practice()
    plan.check_inputs()

    async def simulate(decide: gym.Decide) -> gym.Outcome:
        history: list[gym.Payload] = [{"role": "user", "content": "Count the pears."}]
        request = {"model": plan.model.requested, "input": history}
        written = None
        for tool, result in [("read", "pear\nlime\npear\n"), ("write", "ok")]:
            action = await decide(request)
            call = action["output"][0]
            if call["name"] != tool:
                raise ValueError(f"expected {tool}")
            args = json.loads(call["arguments"])
            print(tool, args["path"])
            if tool == "write":
                written = args["content"]
            history.append(call)
            history.append(
                {
                    "type": "function_call_output",
                    "call_id": call["call_id"],
                    "output": result,
                }
            )

        final = await decide(request)
        correct = written == "2\n" and final["output"][0]["type"] == "message"
        return gym.Outcome(
            status="graded", reward_valid=True, rewards={"reward": float(correct)}
        )

    episode = gym.Episode(plan, plan.trial(), simulate)
    end = await episode.rollout(gym.practice)
    print(f"simulation only: {len(episode.turns)} decisions, reward {end.reward}")


if __name__ == "__main__":
    asyncio.run(main())

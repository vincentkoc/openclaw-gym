"""Try three policy decisions in memory. The tool results and grade are synthetic."""

import asyncio
import json

import openclaw_gym as gym


async def main() -> None:
    async with gym.demo() as episode:
        frame = await episode.reset()
        while frame.observation is not None:
            action = gym.practice(frame.observation)
            call = action["output"][0]
            if call["type"] == "function_call":
                print(call["name"], json.loads(call["arguments"])["path"])
            frame = await episode.step(action)
        print(f"simulation only: {len(episode.turns)} decisions, reward {frame.reward}")


if __name__ == "__main__":
    asyncio.run(main())

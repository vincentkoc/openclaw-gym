"""Learn one index per query from Hugging Face rows. Test it through Gymnasium."""

import asyncio
from statistics import fmean

from openclaw_gym.examples import sqlite
from openclaw_gym.examples.inbox.environment.workload import INDEXES
from openclaw_gym.gymnasium import OpenClawEnv
from openclaw_gym.huggingface import inbox_dataset


async def learn() -> dict[str, str]:
    rows = await inbox_dataset()
    columns = {sql: name for name, sql in INDEXES.items()}

    # The write chooses the index. Only the finish step receives a reward.
    writes = {
        row["episode"]: columns[row["content"].strip()]
        for row in rows
        if row["action"] == "write"
    }
    rewards: dict[str, dict[str, list[float]]] = {}
    for row in rows:
        if row["terminated"]:
            index = writes[row["episode"]]
            for group in ("shared", row["query_family"]):
                rewards.setdefault(group, {}).setdefault(index, []).append(
                    row["reward"]
                )

    return sqlite.winners(
        {
            group: {index: fmean(scores) for index, scores in actions.items()}
            for group, actions in rewards.items()
        }
    )


def score(search: str, columns: str) -> float:
    # The default episode uses an unseen 50,000-row inbox.
    choose = sqlite.policy({search: columns})
    with OpenClawEnv(sqlite.episode(search)) as env:
        request, _ = env.reset()
        while True:
            request, reward, terminated, truncated, info = env.step(choose(request))
            if terminated or truncated:
                if terminated and info["reward_known"]:
                    return reward
                break
    raise RuntimeError("The inbox trial did not receive a grade.")


if __name__ == "__main__":
    best = asyncio.run(learn())
    print(f"Shared index · {best['shared']}")
    for family in ("mailbox", "sender"):
        shared = score(family, best["shared"])
        learned = score(family, best[family])
        print(f"{family} · {shared:.4f} -> {learned:.4f} with {best[family]}")

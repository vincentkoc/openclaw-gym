"""Turn synthetic SQLite training rewards into preference pairs for TRL."""

import argparse
import asyncio
import json
from collections.abc import Iterator
from pathlib import Path

from openclaw_gym.examples import sqlite
from openclaw_gym.examples.inbox.environment.workload import INDEXES, QUERIES


def pairs(scores: sqlite.Scores) -> Iterator[dict[str, str]]:
    best = sqlite.winners(scores)
    for family, rewards in scores.items():
        winner = best[family]
        prompt = (
            "Write one SQLite CREATE INDEX statement to speed up this query.\n\n"
            + QUERIES[family]
        )
        for index, reward in rewards.items():
            if reward < rewards[winner]:
                yield {
                    "prompt": prompt,
                    "chosen": INDEXES[winner],
                    "rejected": INDEXES[index],
                }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output
    rows = list(pairs(asyncio.run(sqlite.train())))
    output.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row) + "\n")
    print(f"{len(rows)} synthetic preference pairs in {output}")

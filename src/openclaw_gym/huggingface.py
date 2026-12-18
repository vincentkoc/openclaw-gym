"""Local, in-memory Hugging Face Datasets for training decisions."""

import asyncio
import json
import sqlite3
from collections.abc import Iterable
from pathlib import Path

from datasets import Dataset, Features, Json, Split, Value

from openclaw_gym.trace import Trace


def as_dataset(traces: Iterable[Trace]) -> Dataset:
    """Materialize transition-v1 in order without populating a shared cache."""
    # from_list takes column names from the first row. The episode record
    # usually arrives on a later row, and native tool schemas vary by turn.
    rows = [{"episode": None, **row} for trace in traces for row in trace.transitions()]
    if not rows:
        raise ValueError("no submitted responses to export")
    features = Features(
        {
            "schema_version": Value("string"),
            "manifest": Value("string"),
            "trial": Value("string"),
            "attempt": Value("string"),
            "step": Value("int64"),
            "task": Value("string"),
            "observation": Json(),
            "action": Json(),
            "next_observation": Json(),
            "reward": Value("float64"),
            "terminated": Value("bool"),
            "truncated": Value("bool"),
            "requested_ms": Value("int64"),
            "answered_ms": Value("int64"),
            "usage": {k: Value("int64") for k in ("input", "cached", "output")},
            "episode": Json(),
        }
    )
    return Dataset.from_list(rows, features=features, split=Split.TRAIN)


def save_dataset(traces: Iterable[Trace], path: Path) -> int:
    """Write a fresh local dataset directory readable by load_from_disk."""
    dataset = as_dataset(traces)
    path.mkdir(mode=0o700)
    dataset.save_to_disk(str(path.absolute()))
    for file in path.iterdir():
        if file.is_file():
            file.chmod(0o600)
    return len(dataset)


async def inbox_dataset() -> Dataset:
    """Generate public examples from the teaching policy, never private traces."""
    from openclaw_gym.examples import sqlite

    rows = []
    episodes = 0
    async for trial in sqlite.training_episodes():
        env = trial.episode
        if env.plan.split != "train" or not env.outcome or not env.outcome.rewards:
            raise ValueError("expected a graded training episode")
        scores = env.outcome.rewards
        observations = []
        for turn in env.turns:
            item = turn.request["input"][-1]
            observations.append(item["output"] if "output" in item else item["content"])
        for i, turn in enumerate(env.turns):
            if turn.response is None:
                raise ValueError("incomplete inbox episode")
            (action,) = turn.response["output"]
            args = json.loads(action.get("arguments", "{}"))
            last = i + 1 == len(env.turns)
            rows.append(
                {
                    "episode": episodes,
                    "step": i,
                    "seed": trial.seed,
                    "query_family": trial.search,
                    "observation": observations[i],
                    "action": action.get("name", "finish"),
                    "path": args.get("path"),
                    "content": args.get("content"),
                    "next_observation": None if last else observations[i + 1],
                    "reward": trial.reward if last else 0.0,
                    "terminated": last,
                    "before_steps": int(scores["before_steps"]) if last else None,
                    "after_steps": int(scores["after_steps"]) if last else None,
                    "matching_rows": int(scores["matching_rows"]) if last else None,
                }
            )
        episodes += 1
    return Dataset.from_list(rows, split=Split.TRAIN)


async def save_inbox_samples(path: Path) -> tuple[int, int]:
    return await asyncio.to_thread(_write_samples, path, await inbox_dataset())


def _write_samples(path: Path, samples: Dataset) -> tuple[int, int]:
    from openclaw_gym.examples import sqlite
    from openclaw_gym.hub import write_license

    episodes = len(samples.unique("episode"))
    path.mkdir(mode=0o700)
    write_license(path)
    (path / "data").mkdir()
    samples.to_parquet(str(path / "data/train.parquet"))
    (path / "README.md").write_text(f"""---
pretty_name: OpenClaw Gym SQLite training decisions
license: mit
tags: [reinforcement-learning, sqlite, synthetic]
---

# Which index helps?

Compare five indexes for mailbox and sender queries. The teaching policy tries
each choice on two synthetic inboxes of {sqlite.TRAINING_ROWS:,} rows. File access is
simulated. SQLite {sqlite3.sqlite_version} runs each query with and without the index.

The train split contains {episodes} episodes and {len(samples)} decisions. Group by
`episode`, order by `step` and inspect the `write` action's SQL in `content`.
The final `finish` row scores the fraction of VM steps saved, floored at zero,
if all 20 results match. Earlier rewards are zero. Counts vary by SQLite version.

This is a small worked example for comparing policies. It contains no model
calls, private traces, held-out inboxes or benchmark tasks.

From a local snapshot, inspect the first migration and its terminal reward.

```python
from datasets import load_dataset

rows = load_dataset(".", split="train")
print(rows[1]["content"], rows[2]["reward"])
```
""")
    return episodes, len(samples)

"""Learn an index for each query shape, then try it on a fresh inbox."""

import json
from collections.abc import AsyncIterator, Callable, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from statistics import fmean
from textwrap import indent

from openclaw_gym.accounting import Turn
from openclaw_gym.episode import Episode, Outcome, Payload
from openclaw_gym.examples.inbox.environment.workload import (
    FRESH_ROWS,
    FRESH_SEED,
    INDEXES,
    QUERIES,
    measure,
)
from openclaw_gym.manifest import Manifest, Model, TaskRef, TrialSpec
from openclaw_gym.policy import _file_action
from openclaw_gym.runner import _file_episode

TASKS = Path(__file__).resolve().parents[1]
TASK = TASKS / "examples/inbox"
MODEL = "sqlite-index-v1"
TRAINING_SEEDS = (13, 43)
TRAINING_ROWS = 8_000
type Scores = dict[str, dict[str, float]]


def plan() -> Manifest:
    template = Manifest.practice()
    return Manifest.training(
        trials=(TrialSpec(id="inbox", task=TaskRef.from_local(TASK)),),
        openclaw=template.openclaw,
        limits=template.limits,
        model=Model(
            provider="fixture",
            requested=MODEL,
            resolved=MODEL,
            thinking="off",
            service_tier=None,
        ),
    )


def policy(choices: dict[str, str]) -> Callable[[Payload], Payload]:
    """Choose an index only after the read tool returns the actual query."""

    def decide(request: Payload) -> Payload:
        last = request["input"][-1]
        if last.get("type") != "function_call_output":
            return _file_action(MODEL, "read", {"path": "query.sql"})
        if last["call_id"] == "call_read":
            (search,) = (
                key for key in QUERIES if f"WHERE {key}_id =" in last["output"]
            )
            sql = INDEXES[choices[search]]
            return _file_action(
                MODEL, "write", {"path": "out/index.sql", "content": sql + "\n"}
            )
        if last["call_id"] == "call_write":
            return _file_action(MODEL, "finish", {})
        raise ValueError("unexpected tool result")

    return decide


def episode(search: str, *, seed: int = FRESH_SEED, rows: int = FRESH_ROWS) -> Episode:
    """Simulate file access. SQLite executes the query and computes the reward."""
    return _file_episode(
        plan(),
        (TASK / "instruction.md").read_text(),
        "query.sql",
        QUERIES[search],
        "out/index.sql",
        partial(measure, search, seed=seed, rows=rows),
    )


@dataclass(frozen=True)
class TrainingEpisode:
    search: str
    columns: str
    seed: int
    episode: Episode
    reward: float


async def training_episodes() -> AsyncIterator[TrainingEpisode]:
    """Run the training grid without using the fresh inbox reserved for the demo."""
    for search in QUERIES:
        for columns in INDEXES:
            for seed in TRAINING_SEEDS:
                env = episode(search, seed=seed, rows=TRAINING_ROWS)
                end = await env.rollout(policy({search: columns}))
                if not end.terminated or end.reward is None:
                    raise ValueError("index trial did not finish")
                yield TrainingEpisode(search, columns, seed, env, end.reward)


async def train() -> Scores:
    """Explore each action twice. Only the terminal rewards update the table."""
    rewards: dict[str, dict[str, list[float]]] = {
        search: {columns: [] for columns in INDEXES} for search in QUERIES
    }
    async for trial in training_episodes():
        rewards[trial.search][trial.columns].append(trial.reward)
    return {
        search: {columns: fmean(values) for columns, values in row.items()}
        for search, row in rewards.items()
    }


def winners(scores: Scores) -> dict[str, str]:
    return {search: max(row, key=row.__getitem__) for search, row in scores.items()}


def show_scores(scores: Scores) -> None:
    count = len(QUERIES) * len(INDEXES) * len(TRAINING_SEEDS)
    print(f"Mean reward over {count} training episodes")
    print(f"{'Index columns':<29} {'Mailbox':>8} {'Sender':>8}")
    for columns in INDEXES:
        print(
            f"{columns:<29} {scores['mailbox'][columns]:8.3f} {scores['sender'][columns]:8.3f}"
        )


def show_result(outcome: Outcome, turns: Sequence[Turn]) -> None:
    values = outcome.rewards
    if outcome.status != "graded" or not values or values.get("matching_rows") != 20:
        raise ValueError(
            f"inbox trial did not return 20 matching rows ({outcome.status})"
        )
    # Report the migration the policy actually submitted.
    _, write, _ = turns
    assert write.response is not None
    action = write.response["output"][0]
    sql = json.loads(action["arguments"])["content"].strip()
    if action["name"] != "write" or sql not in INDEXES.values():
        raise ValueError("expected the policy to write a known index")
    print(f"\nFresh inbox with {FRESH_ROWS:,} messages")
    print("read query.sql")
    print(indent(QUERIES["mailbox"].strip(), "  "))
    print(f"write out/index.sql\n  {sql}")
    print(
        f"{values['before_steps']:,.0f} -> {values['after_steps']:,.0f} SQLite VM steps"
    )
    print(
        f"{values['matching_rows']:.0f} rows unchanged, reward {values['reward']:.4f}"
    )

"""Run the offline learning examples on synthetic training data."""

import asyncio
import json

from examples import learn_index, preferences
from openclaw_gym.examples.inbox.environment.workload import INDEXES, QUERIES

from .test_examples import example


def test_learned_indexes_improve_on_one_shared_choice():
    best = asyncio.run(learn_index.learn())
    improvements = []
    for search in QUERIES:
        assert best[search] == f"{search}_id, received_at"
        shared = learn_index.score(search, best["shared"])
        learned = learn_index.score(search, best[search])
        improvements.append(learned - shared)
    assert min(improvements) >= 0 and max(improvements) > 0


def test_preference_file_pairs_the_same_query_with_different_actions(
    tmp_path, monkeypatch
):
    path = tmp_path / "runs/pairs.jsonl"
    example(monkeypatch, "preferences", "--output", path)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert {row["chosen"] for row in rows} == {
        INDEXES[f"{search}_id, received_at"] for search in QUERIES
    }
    for row in rows:
        assert set(row) == {"prompt", "chosen", "rejected"}
        assert row["rejected"] != row["chosen"]
        assert row["rejected"] in INDEXES.values()
        (search,) = (
            name for name, query in QUERIES.items() if row["prompt"].endswith(query)
        )
        assert row["chosen"] == INDEXES[f"{search}_id, received_at"]


def test_preference_export_never_labels_a_tie_as_worse():
    scores = {
        "sender": {"sender_id": 1.0, "sender_id, received_at": 1.0, "mailbox_id": 0.0}
    }
    (pair,) = preferences.pairs(scores)
    assert pair["rejected"] == INDEXES["mailbox_id"]

"""The inbox tutorial earns its reward from real queries on synthetic data."""

import asyncio
import json
import subprocess

import pytest

from openclaw_gym import Trace
from openclaw_gym.examples import sqlite
from openclaw_gym.examples.inbox.environment.workload import INDEXES, measure, verify


def test_index_preserves_results_and_reduces_query_work():
    score = measure("mailbox", INDEXES["mailbox_id, received_at"], seed=43, rows=8000)
    assert score["matching_rows"] == 20
    assert 0 < score["after_steps"] < score["before_steps"] / 10
    assert score["reward"] == 1 - score["after_steps"] / score["before_steps"]


@pytest.mark.parametrize("submission", [None, "", "SELECT 1", "CREATE TABLE other(x)"])
def test_verifier_only_accepts_the_offered_migrations(submission):
    assert measure("sender", submission, seed=43, rows=8000) == {"reward": 0}


def test_verifier_grades_the_submitted_file(tmp_path):
    path = tmp_path / "index.sql"
    assert verify(path) == {"reward": 0}
    path.write_bytes(b"\xff")
    assert verify(path) == {"reward": 0}
    path.write_text(INDEXES["mailbox_id, received_at"] + "\n")
    link = tmp_path / "link"
    link.symlink_to(path)
    assert verify(link) == {"reward": 0}
    assert verify(path)["reward"] > 0.9


def test_same_policy_chooses_different_indexes_after_reading_each_query():
    scores = asyncio.run(sqlite.train())
    choices = sqlite.winners(scores)
    assert choices == {
        "mailbox": "mailbox_id, received_at",
        "sender": "sender_id, received_at",
    }
    choose = sqlite.policy(choices)
    for search, columns in choices.items():
        env = sqlite.episode(search)
        end = asyncio.run(env.rollout(choose))
        assert end.terminated and end.reward is not None and 0.9 < end.reward < 1
        read, write, _ = env.turns
        assert read.response and write.response
        assert json.loads(read.response["output"][0]["arguments"]) == {
            "path": "query.sql"
        }
        assert json.loads(write.response["output"][0]["arguments"]) == {
            "path": "out/index.sql",
            "content": INDEXES[columns] + "\n",
        }

    wrong = sqlite.policy({"mailbox": choices["sender"]})
    end = asyncio.run(sqlite.episode("mailbox").rollout(wrong))
    assert end.terminated and end.reward == 0


def test_training_follows_the_terminal_rewards(monkeypatch):
    def grade(search, submission, *, seed, rows):
        return {"reward": float(submission.strip() == INDEXES["received_at"])}

    monkeypatch.setattr(sqlite, "measure", grade)
    assert sqlite.winners(asyncio.run(sqlite.train())) == {
        "mailbox": "received_at",
        "sender": "received_at",
    }

    def broken(_):
        raise ValueError("failed to choose")

    monkeypatch.setattr(sqlite, "policy", lambda _: broken)
    with pytest.raises(ValueError, match="did not finish"):
        asyncio.run(sqlite.train())


def test_installed_inbox_tutorial_runs_without_a_checkout(tmp_path):
    result = subprocess.run(
        ["openclaw-gym", "demo", "sqlite"],
        cwd=tmp_path,
        text=True,
        capture_output=True,
        check=True,
        timeout=45,
    )
    assert "Mean reward over 20 training episodes" in result.stdout
    assert "read query.sql" in result.stdout
    assert "WHERE mailbox_id = ?" in result.stdout
    assert (
        "write out/index.sql\n  " + INDEXES["mailbox_id, received_at"] in result.stdout
    )
    assert "20 rows unchanged" in result.stdout
    assert "SQLite VM steps" in result.stdout
    assert not list(tmp_path.iterdir())


def test_native_tutorial_stops_on_missing_package_and_keeps_the_failed_trace(tmp_path):
    output = tmp_path / "inbox"
    args = ["openclaw-gym", "demo", "sqlite", "--output", output]
    missing = subprocess.run(
        args, check=False, capture_output=True, text=True, timeout=45
    )
    assert missing.returncode == 2 and "supply both" in missing.stderr
    assert not output.exists()
    result = subprocess.run(
        [*args, "--package", tmp_path / "missing.tgz"],
        check=False,
        capture_output=True,
        text=True,
        timeout=45,
    )
    assert result.returncode == 1
    assert "rows unchanged" not in result.stdout
    trace = Trace.load(output / "0001.json")
    assert trace.manifest == sqlite.plan()
    assert trace.outcome.status == "setup_failed" and trace.final.reward is None

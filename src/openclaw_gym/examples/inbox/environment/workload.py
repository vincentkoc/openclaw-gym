"""SQLite query work, shared by offline training and the Harbor verifier."""

import json
import random
import sqlite3
from contextlib import closing
from pathlib import Path

MAILBOX = Path(__file__).with_name("query.sql").read_text()
FRESH_SEED = 97
FRESH_ROWS = 50_000
QUERIES = {"mailbox": MAILBOX, "sender": MAILBOX.replace("mailbox_id", "sender_id")}
INDEXES = {
    columns: f"CREATE INDEX lookup ON messages({columns});"
    for columns in (
        "received_at",
        "mailbox_id",
        "sender_id",
        "mailbox_id, received_at",
        "sender_id, received_at",
    )
}


def _read(db: sqlite3.Connection, query: str) -> tuple[list[tuple], int]:
    steps = 0

    def tick() -> int:
        nonlocal steps
        steps += 1
        return 0

    # Count the SELECT alone. Setup, index creation and machine speed don't score.
    db.set_progress_handler(tick, 1)
    try:
        messages = db.execute(query, (7,)).fetchall()
    finally:
        db.set_progress_handler(None, 0)
    return messages, steps


def measure(
    search: str, submission: str | None, *, seed: int, rows: int
) -> dict[str, float]:
    # Never execute SQL supplied by an agent. Select a known migration by exact match.
    submitted = (submission or "").strip()
    migration = next((sql for sql in INDEXES.values() if sql == submitted), None)
    if migration is None:
        return {"reward": 0.0}

    rng = random.Random(seed)
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute(
            "CREATE TABLE messages(id INTEGER PRIMARY KEY, mailbox_id INTEGER, "
            "sender_id INTEGER, unread INTEGER, received_at INTEGER, subject TEXT)"
        )
        db.executemany(
            "INSERT INTO messages VALUES (NULL, ?, ?, ?, ?, ?)",
            (
                (
                    rng.randrange(32),
                    rng.randrange(64),
                    rng.randrange(4) == 0,
                    i,
                    f"Message {i}",
                )
                for i in range(rows)
            ),
        )
        original, before = _read(db, QUERIES[search])
        db.execute(migration)
        indexed, after = _read(db, QUERIES[search])

    if len(original) != 20 or original != indexed:
        return {"reward": 0.0}
    return {
        "before_steps": before,
        "after_steps": after,
        "matching_rows": len(original),
        "reward": max(0.0, 1 - after / before),
    }


def verify(path: Path) -> dict[str, float]:
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 1024:
        return {"reward": 0.0}
    answer = path.read_text(encoding="utf-8", errors="replace")
    return measure("mailbox", answer, seed=FRESH_SEED, rows=FRESH_ROWS)


if __name__ == "__main__":
    print(json.dumps(verify(Path("/app/out/index.sql"))))

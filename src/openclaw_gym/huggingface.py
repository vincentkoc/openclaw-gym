"""Local, in-memory Hugging Face Datasets for training decisions."""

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

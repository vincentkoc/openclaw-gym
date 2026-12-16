"""Inspect training transitions in memory. Requires the huggingface extra."""

import argparse
from pathlib import Path

from openclaw_gym import Trace
from openclaw_gym.huggingface import as_dataset


def inspect(paths: list[Path]) -> None:
    rows = as_dataset(Trace.load(path) for path in paths)
    print(f"{len(rows)} training transitions")
    for row in rows.select_columns(
        ["trial", "step", "reward", "terminated", "truncated"]
    ):
        print(row)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", nargs="+", type=Path)
    inspect(parser.parse_args().traces)

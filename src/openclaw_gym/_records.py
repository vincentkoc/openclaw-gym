"""Strict data records and private, write-once JSON files."""

import os
from pathlib import Path
from typing import Self, TextIO

from pydantic import BaseModel, ConfigDict


def create_private(path: str | Path) -> TextIO:
    return open(
        path,
        "x",
        encoding="utf-8",
        opener=lambda name, flags: os.open(name, flags, 0o600),
    )


class Record(BaseModel):
    model_config = ConfigDict(
        extra="forbid", frozen=True, strict=True, allow_inf_nan=False
    )


class JsonRecord(Record):
    @classmethod
    def load(cls, path: str | Path) -> Self:
        """Read a local JSON file and validate it against this schema."""
        return cls.model_validate_json(Path(path).read_bytes())

    def save(self, path: str | Path, *, indent: int | None = None) -> None:
        """Write a new, owner-only JSON file. Never overwrite an existing path."""
        with create_private(path) as file:
            file.write(self.model_dump_json(indent=indent) + "\n")

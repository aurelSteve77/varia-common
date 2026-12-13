"""JSON Lines helpers for tasks and episodes."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from pathlib import Path

from pydantic import BaseModel


def write_jsonl[M: BaseModel](path: str | Path, records: Iterable[M]) -> int:
    """Write Pydantic records to ``path``, one JSON object per line. Returns the count."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(record.model_dump_json(by_alias=True) + "\n")
            count += 1
    return count


def read_jsonl[M: BaseModel](path: str | Path, model: type[M]) -> Iterator[M]:
    """Yield validated records of type ``model`` from a JSON Lines file."""
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield model.model_validate_json(line)

"""Export JSON Schemas of the shared models, consumed by varia-front to generate TS types."""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel

from varia_common.answer import AgentAnswer
from varia_common.episode import Episode
from varia_common.graphs import TaskGraphs
from varia_common.task import GoldAnswer, TaskRecord, TaskSpec

EXPORTED: dict[str, type[BaseModel]] = {
    "AgentAnswer": AgentAnswer,
    "Episode": Episode,
    "GoldAnswer": GoldAnswer,
    "TaskGraphs": TaskGraphs,
    "TaskRecord": TaskRecord,
    "TaskSpec": TaskSpec,
}


def export_schemas(out_dir: str | Path) -> list[Path]:
    """Write one ``<Model>.schema.json`` file per exported model."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for name, model in EXPORTED.items():
        path = out / f"{name}.schema.json"
        schema = model.model_json_schema(by_alias=True)
        path.write_text(json.dumps(schema, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        written.append(path)
    return written

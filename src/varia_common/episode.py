"""Episode traces: what happened during one agent run. Used for SFT, RL and evaluation."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from varia_common.answer import AgentAnswer
from varia_common.scoring import RewardBreakdown
from varia_common.task import EvidenceRef


class ToolName(StrEnum):
    LIST_TABLES = "list_tables"
    DESCRIBE_TABLE = "describe_table"
    SEARCH_SCHEMA = "search_schema"
    SQL = "sql"
    PYTHON = "python"
    DRIVER_TREE = "driver_tree"
    LINEAGE = "lineage"
    DECOMPOSE = "decompose"
    SUBMIT = "submit"


class ToolCall(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: ToolName
    arguments: dict[str, Any] = Field(default_factory=dict)
    output: str = ""
    error: str | None = None
    blocked: bool = False
    """The safety layer refused the call (write query, sandbox escape...)."""
    duration_ms: float | None = None
    consulted: tuple[EvidenceRef, ...] = ()
    """Objects this call actually inspected, used for the evidence-coverage reward term."""


class TokenRecord(BaseModel):
    """Exact tokens of one model call, as logged by the token proxy."""

    model_config = ConfigDict(extra="forbid")

    prompt_token_ids: list[int]
    completion_token_ids: list[int]
    completion_logprobs: list[float] | None = None


class Turn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    index: int
    assistant_text: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tokens: TokenRecord | None = None


class TrajectorySource(StrEnum):
    """Origin of a trajectory, used to compare SFT data sources."""

    ROLLOUT = "rollout"
    SCRIPTED_EXPERT = "scripted_expert"
    SELF_DISTILLATION = "self_distillation"
    FRONTIER = "frontier"


class Episode(BaseModel):
    model_config = ConfigDict(extra="forbid")

    episode_id: str
    task_id: str
    model: str
    harness: str = "varia-langgraph"
    source: TrajectorySource = TrajectorySource.ROLLOUT
    started_at: datetime
    turns: list[Turn] = Field(default_factory=list)
    answer: AgentAnswer | None = None
    format_error: str | None = None
    reward: RewardBreakdown | None = None

    @property
    def n_tool_calls(self) -> int:
        return sum(len(t.tool_calls) for t in self.turns)

    def consulted_evidence(self) -> set[EvidenceRef]:
        return {ref for t in self.turns for call in t.tool_calls for ref in call.consulted}

"""Shared objects of the Varia project: taxonomy, graphs, tasks, answers, episodes, reward."""

from varia_common.answer import AgentAnswer, CauseClaim
from varia_common.episode import Episode, ToolCall, ToolName, TrajectorySource, Turn
from varia_common.graphs import DriverGraph, LineageGraph, SchemaGraph, TaskGraphs
from varia_common.scoring import RewardBreakdown, RewardWeights, compute_reward
from varia_common.task import (
    Difficulty,
    EvidenceRef,
    GenerationMode,
    GoldAnswer,
    GoldCause,
    Split,
    TaskMeta,
    TaskRecord,
    TaskSpec,
)
from varia_common.taxonomy import CauseType, Verdict

__version__ = "0.1.0"

__all__ = [
    "AgentAnswer",
    "CauseClaim",
    "CauseType",
    "Difficulty",
    "DriverGraph",
    "Episode",
    "EvidenceRef",
    "GenerationMode",
    "GoldAnswer",
    "GoldCause",
    "LineageGraph",
    "RewardBreakdown",
    "RewardWeights",
    "SchemaGraph",
    "Split",
    "TaskGraphs",
    "TaskMeta",
    "TaskRecord",
    "TaskSpec",
    "ToolCall",
    "ToolName",
    "TrajectorySource",
    "Turn",
    "Verdict",
    "compute_reward",
]

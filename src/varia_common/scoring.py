r"""Reward function shared by RL training and evaluation.

    R = w_c * C + w_i * I + C * (w_e * E + w_t * T) - w_f * F

with default weights (0.5, 0.2, 0.2, 0.1, 0.2). E and T only count when the cause is right:
a clean investigation that concludes wrong, or a fast wrong answer, earns nothing extra.
"""

from __future__ import annotations

from collections.abc import Iterable

from pydantic import BaseModel, ConfigDict, Field

from varia_common.answer import AgentAnswer
from varia_common.task import EvidenceRef, GoldAnswer
from varia_common.taxonomy import Verdict


class RewardWeights(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    cause: float = 0.5
    impact: float = 0.2
    evidence: float = 0.2
    efficiency: float = 0.1
    format_penalty: float = 0.2
    impact_full_credit: float = Field(0.05, description="Relative error with full credit.")
    impact_zero_credit: float = Field(0.20, description="Relative error with zero credit.")


class RewardBreakdown(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    cause: float
    impact: float
    evidence: float
    efficiency: float
    format_error: float
    total: float


def _node_base(node_id: str) -> str:
    """``price/South`` -> ``price``."""
    return node_id.split("/", maxsplit=1)[0]


def cause_correct(answer: AgentAnswer, gold: GoldAnswer) -> bool:
    """Verdict, driver node and segment all match the main planted cause."""
    if answer.verdict is not gold.verdict:
        return False
    if gold.verdict is Verdict.NONE:
        return True
    main = gold.main_cause
    if main is None or main.driver_node is None or answer.cause is None:
        return False
    return (
        _node_base(answer.cause.node) == _node_base(main.driver_node)
        and answer.cause.segment == main.segment
    )


def impact_score(
    predicted: float | None, true: float, weights: RewardWeights | None = None
) -> float:
    """Full credit up to ``impact_full_credit`` relative error, zero from ``impact_zero_credit``."""
    weights = weights or RewardWeights()
    if predicted is None:
        return 0.0
    if true == 0:
        return 1.0 if predicted == 0 else 0.0
    error = abs(predicted - true) / abs(true)
    if error <= weights.impact_full_credit:
        return 1.0
    if error >= weights.impact_zero_credit:
        return 0.0
    span = weights.impact_zero_credit - weights.impact_full_credit
    return 1.0 - (error - weights.impact_full_credit) / span


def evidence_coverage(consulted: Iterable[EvidenceRef], gold: GoldAnswer) -> float:
    """Share of the gold evidence path that the agent actually inspected (recall)."""
    path = set(gold.evidence_path)
    if not path:
        return 1.0
    return len(path & set(consulted)) / len(path)


def efficiency_score(n_tool_calls: int, budget: int) -> float:
    if budget <= 0:
        raise ValueError("budget must be positive")
    return max(0.0, 1.0 - n_tool_calls / budget)


def compute_reward(
    answer: AgentAnswer | None,
    gold: GoldAnswer,
    *,
    consulted: Iterable[EvidenceRef],
    n_tool_calls: int,
    tool_budget: int = 30,
    format_error: bool = False,
    weights: RewardWeights | None = None,
) -> RewardBreakdown:
    """Score one episode against the hidden ground truth.

    ``format_error`` covers an invalid answer, an invented column or a blown budget. A missing
    answer (``None``) counts as a format error.
    """
    weights = weights or RewardWeights()
    f = 1.0 if (format_error or answer is None or n_tool_calls > tool_budget) else 0.0
    if answer is None:
        return RewardBreakdown(
            cause=0.0,
            impact=0.0,
            evidence=0.0,
            efficiency=0.0,
            format_error=f,
            total=-weights.format_penalty * f,
        )

    c = 1.0 if cause_correct(answer, gold) else 0.0
    main = gold.main_cause
    if gold.verdict is Verdict.NONE or main is None:
        i = c
    else:
        i = impact_score(answer.impact_eur, main.impact, weights)
    e = evidence_coverage(consulted, gold)
    t = efficiency_score(n_tool_calls, tool_budget)

    total = (
        weights.cause * c
        + weights.impact * i
        + c * (weights.evidence * e + weights.efficiency * t)
        - weights.format_penalty * f
    )
    return RewardBreakdown(cause=c, impact=i, evidence=e, efficiency=t, format_error=f, total=total)

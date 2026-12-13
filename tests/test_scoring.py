from __future__ import annotations

import pytest

from varia_common.answer import AgentAnswer, CauseClaim
from varia_common.scoring import compute_reward, impact_score
from varia_common.task import EvidenceKind, EvidenceRef, GoldAnswer, GoldCause
from varia_common.taxonomy import CauseType, Verdict


def _answer(**overrides: object) -> AgentAnswer:
    base: dict[str, object] = {
        "verdict": Verdict.BUSINESS,
        "cause": CauseClaim(node="price", segment={"region": "South"}),
        "impact_eur": -1_020_000.0,
        "evidence": ("fct_sales.net_amount", "dim_region.region_name", "dag:price/South"),
    }
    base.update(overrides)
    return AgentAnswer.model_validate(base)


def test_perfect_answer(price_gold: GoldAnswer) -> None:
    consulted = set(price_gold.evidence_path)
    r = compute_reward(_answer(), price_gold, consulted=consulted, n_tool_calls=6)
    assert r.cause == 1.0
    assert r.impact == 1.0
    assert r.evidence == 1.0
    assert r.total == pytest.approx(0.5 + 0.2 + 0.2 + 0.1 * (1 - 6 / 30))


def test_wrong_segment_gets_no_evidence_bonus(price_gold: GoldAnswer) -> None:
    answer = _answer(cause=CauseClaim(node="price", segment={"region": "North"}))
    r = compute_reward(answer, price_gold, consulted=set(price_gold.evidence_path), n_tool_calls=6)
    assert r.cause == 0.0
    assert r.total == pytest.approx(0.2 * r.impact)


def test_lucky_guess_scores_less_than_grounded(price_gold: GoldAnswer) -> None:
    grounded = compute_reward(
        _answer(), price_gold, consulted=set(price_gold.evidence_path), n_tool_calls=6
    )
    lucky = compute_reward(_answer(), price_gold, consulted=set(), n_tool_calls=6)
    assert lucky.total < grounded.total


def test_missing_answer_is_penalised(price_gold: GoldAnswer) -> None:
    r = compute_reward(None, price_gold, consulted=set(), n_tool_calls=3)
    assert r.total == pytest.approx(-0.2)


def test_control_task() -> None:
    gold = GoldAnswer(
        task_id="c-1",
        verdict=Verdict.NONE,
        causes=(GoldCause(cause_type=CauseType.NO_ANOMALY, driver_node=None, impact=0.0),),
        evidence_path=(EvidenceRef(kind=EvidenceKind.DRIVER, ref="revenue"),),
    )
    r = compute_reward(
        AgentAnswer(verdict=Verdict.NONE), gold, consulted=set(gold.evidence_path), n_tool_calls=3
    )
    assert r.cause == 1.0
    assert r.total > 0.9


@pytest.mark.parametrize(
    ("predicted", "expected"),
    [(100.0, 1.0), (104.0, 1.0), (112.5, 0.5), (130.0, 0.0), (None, 0.0)],
)
def test_impact_score(predicted: float | None, expected: float) -> None:
    assert impact_score(predicted, 100.0) == pytest.approx(expected)

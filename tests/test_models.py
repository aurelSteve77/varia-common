from __future__ import annotations

import pytest
from pydantic import ValidationError

from varia_common.answer import AgentAnswer, CauseClaim
from varia_common.graphs import DriverGraph, DriverNode, DriverOp, LineageGraph, LineageNode
from varia_common.task import EvidenceKind, EvidenceRef, GoldAnswer, GoldCause
from varia_common.taxonomy import CauseType, Verdict


def test_cause_type_family() -> None:
    assert CauseType.PRICE.verdict is Verdict.BUSINESS
    assert CauseType.UNIT_CHANGE.verdict is Verdict.DATA
    assert CauseType.NO_ANOMALY.verdict is Verdict.NONE


def test_driver_path(drivers: DriverGraph) -> None:
    assert drivers.path_to("price/South") == ["revenue", "revenue/South", "price/South"]


def test_driver_cycle_rejected() -> None:
    with pytest.raises(ValidationError, match="cycle"):
        DriverGraph(
            kpi="k",
            root="a",
            nodes=(
                DriverNode(id="a", label="a", op=DriverOp.SUM, children=("b",)),
                DriverNode(id="b", label="b", op=DriverOp.SUM, children=("a",)),
            ),
        )


def test_lineage_upstream() -> None:
    graph = LineageGraph(
        nodes=(
            LineageNode(id="raw_sales"),
            LineageNode(id="stg_sales", upstream=("raw_sales",)),
            LineageNode(id="kpi_revenue", upstream=("stg_sales",)),
        )
    )
    assert graph.upstream_of("kpi_revenue") == ["stg_sales", "raw_sales"]


def test_evidence_roundtrip() -> None:
    for raw in ["fct_sales.net_amount", "dag:price/South", "lineage:stg_sales", "dim_region"]:
        assert str(EvidenceRef.parse(raw)) == raw
    assert EvidenceRef.parse("dag:price").kind is EvidenceKind.DRIVER


def test_answer_verdict_consistency() -> None:
    with pytest.raises(ValidationError):
        AgentAnswer(verdict=Verdict.BUSINESS)
    with pytest.raises(ValidationError):
        AgentAnswer(verdict=Verdict.NONE, cause=CauseClaim(node="price"))
    with pytest.raises(ValidationError):
        AgentAnswer(verdict=Verdict.NONE, explanation="x" * 301)


def test_gold_verdict_consistency() -> None:
    with pytest.raises(ValidationError):
        GoldAnswer(
            task_id="t",
            verdict=Verdict.DATA,
            causes=(GoldCause(cause_type=CauseType.PRICE, driver_node="price", impact=1.0),),
            evidence_path=(),
        )

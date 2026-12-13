from __future__ import annotations

import pytest

from varia_common.graphs import DriverGraph, DriverNode, DriverOp
from varia_common.task import EvidenceKind, EvidenceRef, GoldAnswer, GoldCause
from varia_common.taxonomy import CauseType, Verdict


@pytest.fixture
def drivers() -> DriverGraph:
    return DriverGraph(
        kpi="revenue",
        root="revenue",
        nodes=(
            DriverNode(id="revenue", label="Revenue", op=DriverOp.SUM, children=("revenue/South",)),
            DriverNode(
                id="revenue/South",
                label="Revenue South",
                op=DriverOp.PRODUCT,
                children=("volume/South", "price/South"),
                segment={"region": "South"},
            ),
            DriverNode(id="volume/South", label="Volume South", op=DriverOp.LEAF),
            DriverNode(id="price/South", label="Price South", op=DriverOp.LEAF),
        ),
    )


@pytest.fixture
def price_gold() -> GoldAnswer:
    return GoldAnswer(
        task_id="t-0001",
        verdict=Verdict.BUSINESS,
        causes=(
            GoldCause(
                cause_type=CauseType.PRICE,
                driver_node="price/South",
                segment={"region": "South"},
                impact=-1_000_000.0,
            ),
        ),
        evidence_path=(
            EvidenceRef(kind=EvidenceKind.COLUMN, ref="fct_sales.net_amount"),
            EvidenceRef(kind=EvidenceKind.COLUMN, ref="dim_region.region_name"),
            EvidenceRef(kind=EvidenceKind.DRIVER, ref="price/South"),
        ),
    )

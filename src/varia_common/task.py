"""A Varia task: what the agent sees, and the hidden ground truth used for the reward."""

from __future__ import annotations

from datetime import date
from enum import StrEnum
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from varia_common.taxonomy import CauseType, Verdict


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class GenerationMode(StrEnum):
    """How the task data was produced (see the "Public data and scraping" section of the spec)."""

    REAL_PLUS_PERTURBATION = "real_plus_perturbation"
    """Real public base data (Olist, Online Retail II...) with a planted cause."""

    CALIBRATED_SYNTHETIC = "calibrated_synthetic"
    """Synthetic data drawn from distributions fitted on real data, on a real schema skeleton."""

    REAL = "real"
    """varia-real: a real, documented cause (evaluation only)."""


class Split(StrEnum):
    TRAIN = "train"
    TEST_IN_DISTRIBUTION = "test_id"
    TEST_UNSEEN_CAUSES = "test_unseen_causes"
    TEST_REAL_SCHEMAS = "test_real_schemas"
    TEST_LARGE_SCHEMAS = "test_large_schemas"
    TEST_CONTROLS = "test_controls"
    VARIA_REAL = "varia_real"


class Difficulty(_Model):
    """Generator knobs. Ranges follow the spec."""

    n_tables: int = Field(10, ge=1, le=1000)
    name_obfuscation: int = Field(0, ge=0, le=3)
    n_causes: int = Field(1, ge=0, le=3)
    n_distractors: int = Field(0, ge=0, le=10)
    signal_to_noise: float = Field(3.0, gt=0)
    dag_depth: int = Field(3, ge=1, le=8)
    lineage_depth: int = Field(2, ge=0, le=8)


class Period(_Model):
    start: date
    end: date

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if self.end < self.start:
            raise ValueError("period end is before its start")
        return self


class TaskSpec(_Model):
    """Everything the agent is allowed to see."""

    task_id: str
    question: str = Field(min_length=10)
    kpi: str
    period: Period
    currency: str = "EUR"
    budget_value: float
    actual_value: float

    @property
    def variance(self) -> float:
        return self.actual_value - self.budget_value

    @property
    def variance_pct(self) -> float:
        return self.variance / self.budget_value if self.budget_value else float("nan")


class EvidenceKind(StrEnum):
    COLUMN = "column"
    TABLE = "table"
    DRIVER = "driver"
    LINEAGE = "lineage"


class EvidenceRef(_Model):
    """An object the agent can inspect: ``fct_sales.net_amount``, ``dag:price/South``..."""

    kind: EvidenceKind
    ref: str

    @classmethod
    def parse(cls, raw: str) -> EvidenceRef:
        """Parse the compact string form used in agent answers.

        ``dag:<node>`` is a driver node, ``lineage:<id>`` a lineage node, ``table.column`` a
        column and a bare name a table.
        """
        if raw.startswith("dag:"):
            return cls(kind=EvidenceKind.DRIVER, ref=raw.removeprefix("dag:"))
        if raw.startswith("lineage:"):
            return cls(kind=EvidenceKind.LINEAGE, ref=raw.removeprefix("lineage:"))
        if "." in raw:
            return cls(kind=EvidenceKind.COLUMN, ref=raw)
        return cls(kind=EvidenceKind.TABLE, ref=raw)

    def __str__(self) -> str:
        match self.kind:
            case EvidenceKind.DRIVER:
                return f"dag:{self.ref}"
            case EvidenceKind.LINEAGE:
                return f"lineage:{self.ref}"
            case _:
                return self.ref


class GoldCause(_Model):
    cause_type: CauseType
    driver_node: str | None
    """Driver graph node carrying the cause (``None`` for control tasks)."""
    segment: dict[str, str] = Field(default_factory=dict)
    impact: float
    """Contribution of this cause to the variance, in the task currency."""


class GoldAnswer(_Model):
    """Hidden ground truth. Never shown to the agent."""

    task_id: str
    verdict: Verdict
    causes: tuple[GoldCause, ...]
    evidence_path: tuple[EvidenceRef, ...]
    oracle_sql: str | None = None

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.verdict is Verdict.NONE:
            if any(c.cause_type is not CauseType.NO_ANOMALY for c in self.causes):
                raise ValueError("a control task can only hold the no_anomaly cause")
        elif not self.causes or any(c.cause_type.verdict is not self.verdict for c in self.causes):
            raise ValueError("every planted cause must match the verdict")
        return self

    @property
    def main_cause(self) -> GoldCause | None:
        """The cause with the largest absolute impact."""
        return max(self.causes, key=lambda c: abs(c.impact), default=None)


class TaskMeta(_Model):
    seed: int
    split: Split
    mode: GenerationMode
    difficulty: Difficulty
    source_dataset: str | None = None
    """Public dataset the task is grounded on, e.g. ``olist`` or ``sec_edgar``."""
    generator_version: str


class TaskRecord(_Model):
    """One row of varia-bench. Files (DuckDB, graphs) are referenced by relative path."""

    spec: TaskSpec
    meta: TaskMeta
    warehouse_path: str
    graphs_path: str
    gold: GoldAnswer | None = None
    """Present in training data and in the private copy of the test sets."""

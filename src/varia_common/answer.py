"""The structured answer the agent submits through the ``submit`` tool."""

from __future__ import annotations

from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from varia_common.task import EvidenceRef
from varia_common.taxonomy import Verdict

MAX_EXPLANATION_CHARS = 300


class CauseClaim(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    node: str = Field(description="Driver graph node, e.g. 'price'.")
    segment: dict[str, str] = Field(
        default_factory=dict, description="Dimension filter, e.g. {'region': 'South'}."
    )


class AgentAnswer(BaseModel):
    """JSON payload of ``submit``. Mirrors the format documented in the spec."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    verdict: Verdict
    cause: CauseClaim | None = None
    impact_eur: float | None = None
    evidence: tuple[str, ...] = ()
    explanation: str = Field(default="", max_length=MAX_EXPLANATION_CHARS)

    @model_validator(mode="after")
    def _cause_matches_verdict(self) -> Self:
        if self.verdict is Verdict.NONE and self.cause is not None:
            raise ValueError("verdict 'none' must not name a cause")
        if self.verdict is not Verdict.NONE and self.cause is None:
            raise ValueError("verdicts 'business' and 'data' must name a cause")
        return self

    def evidence_refs(self) -> list[EvidenceRef]:
        return [EvidenceRef.parse(e) for e in self.evidence]

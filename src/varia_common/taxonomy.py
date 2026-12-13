"""Cause taxonomy shared by the generator, the harness, the reward and the evaluation."""

from __future__ import annotations

from enum import StrEnum


class Verdict(StrEnum):
    """Top-level diagnosis the agent must commit to."""

    BUSINESS = "business"
    """The variance is real and driven by the business (price, volume, mix...)."""

    DATA = "data"
    """The variance is an artefact of the data pipeline (duplicated join, unit change...)."""

    NONE = "none"
    """Nothing abnormal: the variance is within statistical noise (control tasks)."""


class CauseType(StrEnum):
    """Every cause the generator can plant. The prefix of each value is its family."""

    # Business causes
    PRICE = "business.price"
    VOLUME = "business.volume"
    MIX = "business.mix"
    SEGMENT_CHURN = "business.segment_churn"
    FX = "business.fx"
    SHIFTED_SEASONALITY = "business.shifted_seasonality"
    CANNIBALIZATION = "business.cannibalization"

    # Data causes
    DUPLICATING_JOIN = "data.duplicating_join"
    DOUBLE_FX_CONVERSION = "data.double_fx_conversion"
    MISSING_FILTER = "data.missing_filter"
    LATE_ARRIVING_DATA = "data.late_arriving_data"
    UNIT_CHANGE = "data.unit_change"

    # Control
    NO_ANOMALY = "none.no_anomaly"

    @property
    def verdict(self) -> Verdict:
        """Verdict implied by the cause type."""
        family = self.value.split(".", maxsplit=1)[0]
        return Verdict(family)


BUSINESS_CAUSES: frozenset[CauseType] = frozenset(
    c for c in CauseType if c.verdict is Verdict.BUSINESS
)
DATA_CAUSES: frozenset[CauseType] = frozenset(c for c in CauseType if c.verdict is Verdict.DATA)

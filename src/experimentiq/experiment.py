"""Analyze one experiment end to end: checks, effects, decision."""

from dataclasses import asdict, dataclass, field
from enum import StrEnum
from typing import Any, Literal

import numpy as np
import pandas as pd

from experimentiq.stats import (
    Effect,
    Summary,
    Values,
    adjust_p_values,
    compare_means,
    compare_rates,
    compare_with_cuped,
    heterogeneity_p_value,
    sample_ratio_p_value,
    standardized_difference,
)

SRM_THRESHOLD = 0.001
BALANCE_THRESHOLD = 0.05

Role = Literal["primary", "secondary", "guardrail"]


@dataclass(frozen=True)
class Metric:
    column: str
    role: Role = "primary"
    higher_is_better: bool = True


@dataclass(frozen=True)
class Plan:
    """Everything that should be decided before looking at results."""

    control: str
    metrics: list[Metric]
    variant_column: str = "variant"
    covariate: str | None = None  # measured before the experiment; used for the primary metric
    balance_columns: list[str] = field(default_factory=list)
    expected_shares: dict[str, float] | None = None  # equal split when omitted
    planned_n_per_group: int | None = None
    minimum_worthwhile: float = 0.0  # smallest primary-metric change worth acting on
    alpha: float = 0.05


class Decision(StrEnum):
    SHIP = "Ship"
    DO_NOT_SHIP = "Do not ship"
    INCONCLUSIVE = "Inconclusive"
    KEEP_RUNNING = "Keep running"
    INVESTIGATE = "Investigate the data"


@dataclass(frozen=True)
class MetricResult:
    metric: Metric
    effect: Effect
    adjusted_p: float


@dataclass(frozen=True)
class ArmResult:
    variant: str
    decision: Decision
    reason: str
    metrics: list[MetricResult]

    @property
    def primary(self) -> MetricResult:
        return next(m for m in self.metrics if m.metric.role == "primary")


@dataclass(frozen=True)
class Analysis:
    plan: Plan
    counts: dict[str, int]
    sample_ratio_p: float
    balance: dict[str, dict[str, float]]
    arms: list[ArmResult]
    warnings: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def is_rate(values: pd.Series) -> bool:
    return bool(values.isin([0, 1]).all())


def _numbers(df: pd.DataFrame, column: str) -> Values:
    return df[column].to_numpy(dtype=np.float64)


def measure(
    control: pd.DataFrame, treatment: pd.DataFrame, column: str, alpha: float,
    covariate: str | None = None,
) -> Effect:
    """Pick the test that fits the metric: CUPED if a covariate is given, else rate or mean."""
    a, b = _numbers(control, column), _numbers(treatment, column)
    if covariate:
        return compare_with_cuped(
            a, b, _numbers(control, covariate), _numbers(treatment, covariate), alpha
        )
    if is_rate(control[column]) and is_rate(treatment[column]):
        return compare_rates(int(a.sum()), len(a), int(b.sum()), len(b), alpha)
    return compare_means(Summary.of(a), Summary.of(b), alpha)


def _check(df: pd.DataFrame, plan: Plan) -> None:
    columns = [plan.variant_column, *(m.column for m in plan.metrics), *plan.balance_columns]
    if plan.covariate:
        columns.append(plan.covariate)
    if missing := [c for c in columns if c not in df.columns]:
        raise ValueError(f"Missing columns: {', '.join(missing)}.")
    if sum(m.role == "primary" for m in plan.metrics) != 1:
        raise ValueError("Choose exactly one primary metric.")
    for column in dict.fromkeys(columns):
        if df[column].isna().any():
            raise ValueError(f"Column '{column}' has missing values. Decide how to treat them.")
        if column != plan.variant_column and not pd.api.types.is_numeric_dtype(df[column]):
            raise ValueError(f"Column '{column}' is not numeric.")
    variants = set(df[plan.variant_column])
    if plan.control not in variants or len(variants) < 2:
        raise ValueError(f"Need the control group '{plan.control}' and at least one other group.")
    if plan.expected_shares is not None and set(plan.expected_shares) != variants:
        raise ValueError("Expected shares must name every group in the data.")


def decide(
    plan: Plan, results: list[MetricResult], sample_ratio_p: float, smallest_group: int
) -> tuple[Decision, str]:
    """Turn results into one recommendation. Order matters: trust, then harm, then gain."""
    primary = next(r for r in results if r.metric.role == "primary")
    sign = 1 if primary.metric.higher_is_better else -1
    # Express the interval so that positive always means better.
    low, high = sorted([sign * primary.effect.ci_low, sign * primary.effect.ci_high])
    significant = primary.adjusted_p < plan.alpha

    if sample_ratio_p < SRM_THRESHOLD:
        return Decision.INVESTIGATE, (
            "Group sizes do not match the planned split, so assignment or logging is probably "
            "broken. No result from this test can be trusted yet."
        )
    for r in results:
        harmed = r.effect.difference * (1 if r.metric.higher_is_better else -1) < 0
        if r.metric.role == "guardrail" and harmed and r.adjusted_p < plan.alpha:
            return Decision.DO_NOT_SHIP, f"It significantly harms '{r.metric.column}', a guardrail."
    if plan.planned_n_per_group and smallest_group < plan.planned_n_per_group:
        return Decision.KEEP_RUNNING, (
            f"The smallest group has {smallest_group:,} of the planned "
            f"{plan.planned_n_per_group:,}. Deciding early inflates false positives."
        )
    if significant and high < 0:
        return Decision.DO_NOT_SHIP, f"It significantly worsens '{primary.metric.column}'."
    if significant and low > plan.minimum_worthwhile:
        return Decision.SHIP, (
            f"It significantly improves '{primary.metric.column}', and the whole interval is "
            "above the smallest change worth acting on."
        )
    if plan.minimum_worthwhile > 0 and high < plan.minimum_worthwhile:
        return Decision.DO_NOT_SHIP, "Even the top of the interval is too small to matter."
    if significant and low > 0:
        return Decision.INCONCLUSIVE, (
            "There is an improvement, but it may be smaller than the smallest change worth "
            "acting on."
        )
    return Decision.INCONCLUSIVE, (
        "The data fits both an improvement and no improvement. This is not evidence of no effect."
    )


def analyze(df: pd.DataFrame, plan: Plan) -> Analysis:
    _check(df, plan)
    groups = {str(name): group for name, group in df.groupby(plan.variant_column, sort=True)}
    control = groups[plan.control]
    treatments = [name for name in groups if name != plan.control]
    counts = {name: len(group) for name, group in groups.items()}
    shares = plan.expected_shares or dict.fromkeys(groups, 1.0)
    srm = sample_ratio_p_value(list(counts.values()), [shares[name] for name in counts])

    effects = {
        (t, m): measure(
            control, groups[t], m.column, plan.alpha,
            plan.covariate if m.role == "primary" else None,
        )
        for t in treatments for m in plan.metrics
    }
    # Each role is its own family, so extra secondary metrics never weaken the primary test.
    adjusted: dict[tuple[str, Metric], float] = {}
    for role in ("primary", "secondary", "guardrail"):
        keys = [k for k in effects if k[1].role == role]
        adjusted |= zip(keys, adjust_p_values([effects[k].p_value for k in keys]), strict=True)

    balance = {
        c: {t: standardized_difference(_numbers(control, c), _numbers(groups[t], c))
            for t in treatments}
        for c in plan.balance_columns
    }
    warnings = [
        f"'{column}' was already different in '{t}' before the experiment ({gap:+.3f} SD)."
        for column, gaps in balance.items() for t, gap in gaps.items()
        if abs(gap) >= BALANCE_THRESHOLD
    ]
    if not any(m.role == "guardrail" for m in plan.metrics):
        warnings.append("No guardrail metric, so possible side effects were not checked.")
    if plan.planned_n_per_group is None:
        warnings.append("No planned sample size was given, so early stopping cannot be ruled out.")

    arms = []
    for t in treatments:
        results = [MetricResult(m, effects[t, m], adjusted[t, m]) for m in plan.metrics]
        decision, reason = decide(plan, results, srm, min(counts[t], len(control)))
        arms.append(ArmResult(t, decision, reason, results))
    if sum(arm.decision is Decision.SHIP for arm in arms) > 1:
        warnings.append(
            "Several variants beat the control. That does not show which is best: compare them "
            "directly, ideally in a follow-up test."
        )
    return Analysis(plan, counts, srm, balance, arms, warnings)


@dataclass(frozen=True)
class SubgroupResult:
    column: str
    metric: str
    variant: str
    effects: dict[str, Effect]
    difference_p: float  # do the subgroups differ from each other?


def compare_subgroups(
    df: pd.DataFrame, plan: Plan, variant: str, column: str, metric: str,
    covariate: str | None = None,
) -> SubgroupResult:
    """Exploratory: does the effect differ between kinds of customers?"""
    effects = {
        str(level): measure(
            part[part[plan.variant_column] == plan.control],
            part[part[plan.variant_column] == variant],
            metric, plan.alpha, covariate,
        )
        for level, part in df.groupby(column, sort=True)
    }
    if len(effects) < 2:
        raise ValueError(f"'{column}' needs at least two values.")
    p = heterogeneity_p_value(list(effects.values()))
    return SubgroupResult(column, metric, variant, effects, p)

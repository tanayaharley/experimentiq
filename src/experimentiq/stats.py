"""Estimate the effect of a treatment: difference, interval, p-value, lift and effect size.

Everything works from summary numbers (count, mean, variance), so the validation can rerun the
exact production code thousands of times.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from math import asin, exp, log, sqrt

import numpy as np
import numpy.typing as npt
from scipy import stats
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import confint_proportions_2indep, proportions_ztest

Values = npt.NDArray[np.float64]


@dataclass(frozen=True)
class Summary:
    n: int
    mean: float
    variance: float

    @classmethod
    def of(cls, values: Values) -> "Summary":
        if len(values) < 2:
            raise ValueError("Each group needs at least two observations.")
        return cls(len(values), float(values.mean()), float(values.var(ddof=1)))


@dataclass(frozen=True)
class Effect:
    """Treatment minus control. `lift` is relative to control: 0.10 means 10% higher."""

    control_mean: float
    treatment_mean: float
    n_control: int
    n_treatment: int
    difference: float
    ci_low: float
    ci_high: float
    p_value: float
    lift: float | None
    lift_low: float | None
    lift_high: float | None
    effect_size: float
    effect_size_name: str
    test: str
    alpha: float
    variance_reduction: float | None = None


def _lift(control: Summary, treatment: Summary, alpha: float) -> tuple[float | None, ...]:
    """Relative change, with an interval from the delta method on log(treatment / control)."""
    if control.mean <= 0 or treatment.mean <= 0:
        return None, None, None
    ratio = treatment.mean / control.mean
    se = sqrt(
        control.variance / (control.n * control.mean**2)
        + treatment.variance / (treatment.n * treatment.mean**2)
    )
    z = float(stats.norm.ppf(1 - alpha / 2))
    return ratio - 1, exp(log(ratio) - z * se) - 1, exp(log(ratio) + z * se) - 1


def compare_means(control: Summary, treatment: Summary, alpha: float = 0.05) -> Effect:
    """Welch's t-test: does not assume the groups have equal variance."""
    a, b = control.variance / control.n, treatment.variance / treatment.n
    if a + b == 0:
        raise ValueError("The metric has no variation, so it cannot be tested.")
    difference, se = treatment.mean - control.mean, sqrt(a + b)
    df = (a + b) ** 2 / (a**2 / (control.n - 1) + b**2 / (treatment.n - 1))
    margin = float(stats.t.ppf(1 - alpha / 2, df)) * se
    pooled_sd = sqrt(
        ((control.n - 1) * control.variance + (treatment.n - 1) * treatment.variance)
        / (control.n + treatment.n - 2)
    )
    lift, lift_low, lift_high = _lift(control, treatment, alpha)
    return Effect(
        control_mean=control.mean, treatment_mean=treatment.mean,
        n_control=control.n, n_treatment=treatment.n,
        difference=difference, ci_low=difference - margin, ci_high=difference + margin,
        p_value=float(2 * stats.t.sf(abs(difference) / se, df)),
        lift=lift, lift_low=lift_low, lift_high=lift_high,
        effect_size=difference / pooled_sd, effect_size_name="Cohen's d",
        test="Welch t-test", alpha=alpha,
    )


def compare_rates(
    control_successes: int, n_control: int, treatment_successes: int, n_treatment: int,
    alpha: float = 0.05,
) -> Effect:
    """Two-proportion z-test, with a Newcombe interval that stays sound for rare events."""
    if min(n_control, n_treatment) < 2:
        raise ValueError("Each group needs at least two observations.")
    total = control_successes + treatment_successes
    if total == 0 or total == n_control + n_treatment:
        raise ValueError("The metric has no variation, so it cannot be tested.")
    p0, p1 = control_successes / n_control, treatment_successes / n_treatment
    _, p_value = proportions_ztest(
        [treatment_successes, control_successes], [n_treatment, n_control]
    )
    low, high = confint_proportions_2indep(
        treatment_successes, n_treatment, control_successes, n_control,
        method="newcomb", compare="diff", alpha=alpha,
    )
    lift, lift_low, lift_high = _lift(
        Summary(n_control, p0, p0 * (1 - p0)), Summary(n_treatment, p1, p1 * (1 - p1)), alpha
    )
    return Effect(
        control_mean=p0, treatment_mean=p1, n_control=n_control, n_treatment=n_treatment,
        difference=p1 - p0, ci_low=float(low), ci_high=float(high), p_value=float(p_value),
        lift=lift, lift_low=lift_low, lift_high=lift_high,
        effect_size=2 * asin(sqrt(p1)) - 2 * asin(sqrt(p0)), effect_size_name="Cohen's h",
        test="Two-proportion z-test", alpha=alpha,
    )


def compare_with_cuped(
    control: Values, treatment: Values, control_before: Values, treatment_before: Values,
    alpha: float = 0.05,
) -> Effect:
    """CUPED: remove the part of the metric that pre-experiment behavior already predicts.

    adjusted = metric - theta * (before - mean(before)), theta = cov(metric, before) / var(before)

    `before` must be measured before assignment. Randomization makes its mean equal across groups
    in expectation, so the adjustment narrows the interval without shifting the estimate.
    """
    x = np.concatenate([control_before, treatment_before])
    # Within-group centering keeps the treatment effect itself out of theta.
    xc, xt = control_before - control_before.mean(), treatment_before - treatment_before.mean()
    spread = float(xc @ xc + xt @ xt)
    if spread == 0:
        raise ValueError("The pre-experiment covariate has no variation.")
    theta = float(xc @ control + xt @ treatment) / spread
    adjusted_control = Summary.of(control - theta * (control_before - x.mean()))
    adjusted_treatment = Summary.of(treatment - theta * (treatment_before - x.mean()))
    raw_c, raw_t = Summary.of(control), Summary.of(treatment)
    effect = compare_means(adjusted_control, adjusted_treatment, alpha)
    before = raw_c.variance / raw_c.n + raw_t.variance / raw_t.n
    after = (
        adjusted_control.variance / raw_c.n + adjusted_treatment.variance / raw_t.n
    )
    return Effect(
        **{**effect.__dict__, "test": "Welch t-test with CUPED",
           "variance_reduction": 1 - after / before}
    )


def adjust_p_values(p_values: Sequence[float]) -> list[float]:
    """Holm: controls the chance of any false positive across a family of tests."""
    if not p_values:
        return []
    return [float(p) for p in multipletests(p_values, method="holm")[1]]


def sample_ratio_p_value(counts: Sequence[int], expected_shares: Sequence[float]) -> float:
    """Chi-square test that groups have the planned sizes. A tiny p means broken assignment."""
    total, weight = sum(counts), sum(expected_shares)
    expected = [total * share / weight for share in expected_shares]
    return float(stats.chisquare(counts, expected).pvalue)


def standardized_difference(control: Values, treatment: Values) -> float:
    """Gap between groups in standard deviations. Used for balance on pre-experiment data."""
    spread = sqrt((control.var(ddof=1) + treatment.var(ddof=1)) / 2)
    return float((treatment.mean() - control.mean()) / spread) if spread else 0.0


def heterogeneity_p_value(effects: Sequence[Effect]) -> float:
    """Cochran's Q: do subgroup effects differ by more than chance? Tests the *difference*
    between subgroups, which 'significant here, not there' does not."""
    z = [float(stats.norm.ppf(1 - e.alpha / 2)) for e in effects]
    weights = np.array(
        [(2 * q / (e.ci_high - e.ci_low)) ** 2 for q, e in zip(z, effects, strict=True)]
    )
    values = np.array([e.difference for e in effects])
    center = float((weights * values).sum() / weights.sum())
    q = float((weights * (values - center) ** 2).sum())
    return float(stats.chi2.sf(q, len(effects) - 1))

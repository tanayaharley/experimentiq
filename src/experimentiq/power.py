"""Plan a test before running it: sample size, detectable effect, power and duration."""

from math import ceil, sqrt

from scipy import optimize, stats


def _z(alpha: float, power: float) -> float:
    return float(stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power))


def _check(alpha: float, power: float) -> None:
    if not (0 < alpha < 1 and 0 < power < 1):
        raise ValueError("alpha and power must be between 0 and 1.")


def sample_size_rate(
    baseline: float, relative_lift: float, alpha: float = 0.05, power: float = 0.8
) -> int:
    """Customers needed per group to detect a relative change in a rate."""
    _check(alpha, power)
    target = baseline * (1 + relative_lift)
    if not (0 < baseline < 1 and 0 < target < 1) or relative_lift == 0:
        raise ValueError("Baseline and target rates must be between 0 and 1, and differ.")
    variance = baseline * (1 - baseline) + target * (1 - target)
    return ceil(_z(alpha, power) ** 2 * variance / (target - baseline) ** 2)


def sample_size_mean(
    difference: float, standard_deviation: float, alpha: float = 0.05, power: float = 0.8,
    covariate_correlation: float = 0.0,
) -> int:
    """Customers needed per group to detect an absolute change in an average.

    A pre-experiment covariate with correlation r cuts the requirement by r squared (CUPED).
    """
    _check(alpha, power)
    if difference == 0 or standard_deviation <= 0 or not -1 < covariate_correlation < 1:
        raise ValueError("Need a non-zero difference, a positive spread and |correlation| < 1.")
    variance = standard_deviation**2 * (1 - covariate_correlation**2)
    return ceil(2 * _z(alpha, power) ** 2 * variance / difference**2)


def detectable_lift_rate(
    baseline: float, n_per_group: int, alpha: float = 0.05, power: float = 0.8
) -> float | None:
    """Smallest relative increase in a rate that n customers per group can reliably detect."""
    _check(alpha, power)

    def gap(lift: float) -> float:
        target = baseline * (1 + lift)
        variance = baseline * (1 - baseline) + target * (1 - target)
        return _z(alpha, power) * sqrt(variance / n_per_group) - (target - baseline)

    largest = (1 - baseline) / baseline * (1 - 1e-9)
    if gap(largest) > 0:
        return None  # not even the largest possible increase is detectable
    return float(optimize.brentq(gap, 1e-9, largest))


def detectable_difference_mean(
    standard_deviation: float, n_per_group: int, alpha: float = 0.05, power: float = 0.8
) -> float:
    """Smallest absolute change in an average that n customers per group can reliably detect."""
    _check(alpha, power)
    return _z(alpha, power) * standard_deviation * sqrt(2 / n_per_group)


def power_rate(
    baseline: float, relative_lift: float, n_per_group: int, alpha: float = 0.05
) -> float:
    """Chance of detecting a true relative change in a rate."""
    target = baseline * (1 + relative_lift)
    se = sqrt((baseline * (1 - baseline) + target * (1 - target)) / n_per_group)
    shift, critical = abs(target - baseline) / se, float(stats.norm.ppf(1 - alpha / 2))
    return float(stats.norm.cdf(shift - critical) + stats.norm.cdf(-shift - critical))


def days_needed(n_per_group: int, groups: int, customers_per_day: int) -> int:
    """Rounded up to whole weeks, so every weekday is equally represented."""
    if customers_per_day <= 0:
        raise ValueError("Daily customers must be positive.")
    return ceil(n_per_group * groups / customers_per_day / 7) * 7

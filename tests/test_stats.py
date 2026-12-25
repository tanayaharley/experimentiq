"""Formulas are checked against independent implementations, not against themselves."""

import numpy as np
import pytest
from scipy import stats as sps
from statsmodels.stats.weightstats import CompareMeans, DescrStatsW

from experimentiq import validate
from experimentiq.stats import (
    Summary,
    adjust_p_values,
    compare_means,
    compare_rates,
    compare_with_cuped,
    heterogeneity_p_value,
    sample_ratio_p_value,
    standardized_difference,
)


@pytest.fixture
def groups():
    rng = np.random.default_rng(0)
    return rng.gamma(2, 3, 400), rng.gamma(2, 3.6, 250)


def test_means_match_scipy_and_statsmodels(groups):
    control, treatment = groups
    e = compare_means(Summary.of(control), Summary.of(treatment))
    assert e.p_value == pytest.approx(sps.ttest_ind(treatment, control, equal_var=False).pvalue)
    low, high = CompareMeans(DescrStatsW(treatment), DescrStatsW(control)).tconfint_diff(
        usevar="unequal"
    )
    assert (e.ci_low, e.ci_high) == pytest.approx((low, high))


def test_rates_match_the_chi_square_test():
    e = compare_rates(100, 1000, 130, 1000)
    table = [[100, 900], [130, 870]]
    assert e.p_value == pytest.approx(sps.chi2_contingency(table, correction=False).pvalue)
    assert e.difference == pytest.approx(0.03)
    assert e.lift == pytest.approx(0.30)


def test_lift_interval_matches_bootstrap(groups):
    control, treatment = groups
    e = compare_means(Summary.of(control), Summary.of(treatment))
    rng = np.random.default_rng(1)
    ratios = [
        rng.choice(treatment, len(treatment)).mean() / rng.choice(control, len(control)).mean() - 1
        for _ in range(4000)
    ]
    assert (e.lift_low, e.lift_high) == pytest.approx(np.percentile(ratios, [2.5, 97.5]), abs=0.015)


def test_swapping_groups_flips_the_sign(groups):
    a, b = Summary.of(groups[0]), Summary.of(groups[1])
    forward, backward = compare_means(a, b), compare_means(b, a)
    assert forward.difference == pytest.approx(-backward.difference)
    assert forward.p_value == pytest.approx(backward.p_value)


def test_cuped_narrows_the_interval_and_keeps_the_estimate():
    rng = np.random.default_rng(2)
    before = rng.normal(50, 10, (2, 5000))
    after = before + rng.normal(0, 5, (2, 5000))
    after[1] += 1.0
    raw = compare_means(Summary.of(after[0]), Summary.of(after[1]))
    cuped = compare_with_cuped(after[0], after[1], before[0], before[1])
    assert cuped.ci_high - cuped.ci_low < 0.6 * (raw.ci_high - raw.ci_low)
    assert cuped.ci_low <= 1.0 <= cuped.ci_high
    assert cuped.variance_reduction == pytest.approx(0.8, abs=0.02)  # r squared = 100 / 125


def test_useless_covariate_changes_nothing():
    rng = np.random.default_rng(3)
    y, x = rng.normal(5, 1, (2, 4000)), rng.normal(0, 1, (2, 4000))
    raw = compare_means(Summary.of(y[0]), Summary.of(y[1]))
    cuped = compare_with_cuped(y[0], y[1], x[0], x[1])
    assert cuped.difference == pytest.approx(raw.difference, abs=0.01)
    assert cuped.variance_reduction == pytest.approx(0, abs=0.01)


def test_holm_by_hand():
    assert adjust_p_values([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert adjust_p_values([]) == []


def test_sample_ratio():
    assert sample_ratio_p_value([5000, 5050], [1, 1]) > 0.5
    assert sample_ratio_p_value([5000, 5500], [1, 1]) < 0.001
    assert sample_ratio_p_value([9000, 1000], [0.9, 0.1]) == pytest.approx(1)


def test_balance_and_heterogeneity():
    x = np.arange(100.0)
    assert standardized_difference(x, x) == 0
    same = compare_rates(100, 1000, 130, 1000)
    opposite = compare_rates(130, 1000, 100, 1000)
    assert heterogeneity_p_value([same, same]) == pytest.approx(1)
    assert heterogeneity_p_value([same, opposite]) < 0.01


def test_unusable_input_is_refused():
    with pytest.raises(ValueError, match="no variation"):
        compare_rates(0, 100, 0, 100)
    with pytest.raises(ValueError, match="no variation"):
        compare_means(Summary(10, 1, 0), Summary(10, 1, 0))
    with pytest.raises(ValueError, match="two observations"):
        Summary.of(np.array([1.0]))
    with pytest.raises(ValueError, match="covariate"):
        compare_with_cuped(np.arange(5.0), np.arange(5.0), np.ones(5), np.ones(5))


def test_lift_is_omitted_when_control_is_not_positive():
    assert compare_means(Summary(50, -1, 1), Summary(50, 1, 1)).lift is None
    assert compare_rates(0, 100, 5, 100).lift is None


def test_validation_passes_quickly():
    report = validate.validate(runs=400, include_real_data=False)
    for section in ("false_positive_rate", "interval_coverage", "power_at_planned_size"):
        assert all(check["ok"] for check in report[section].values()), section
    peeks = report["peeking_false_positive_rate"]
    assert peeks["14_looks"] > 2 * peeks["1_looks"]


def test_validation_would_notice_a_wrong_interval():
    """Guard against a check that can only pass."""
    assert not validate._share(900, 1000, 0.95)["ok"]
    wrong_truth = validate._repeat(validate.rates(0.10, 0.12, 5000), 0.0, None, 1, 300)
    assert wrong_truth["covered"] < 0.5 * 300

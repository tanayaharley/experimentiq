import pytest
from statsmodels.stats.power import NormalIndPower, TTestIndPower

from experimentiq.power import (
    days_needed,
    detectable_difference_mean,
    detectable_lift_rate,
    power_rate,
    sample_size_mean,
    sample_size_rate,
)


def test_sizes_match_statsmodels():
    expected = TTestIndPower().solve_power(0.1, alpha=0.05, power=0.8)
    assert sample_size_mean(0.1, 1.0) == pytest.approx(expected, rel=0.002)
    h = 0.03225  # Cohen's h for 10% against 11%
    expected = NormalIndPower().solve_power(h, alpha=0.05, power=0.8)
    assert sample_size_rate(0.10, 0.10) == pytest.approx(expected, rel=0.05)


def test_size_effect_and_power_agree_with_each_other():
    n = sample_size_rate(0.05, 0.10)
    assert detectable_lift_rate(0.05, n) == pytest.approx(0.10, abs=1e-4)
    assert power_rate(0.05, 0.10, n) == pytest.approx(0.8, abs=1e-3)
    n = sample_size_mean(2.0, 40.0)
    assert detectable_difference_mean(40.0, n) == pytest.approx(2.0, abs=1e-2)


def test_covariate_cuts_the_requirement_by_r_squared():
    assert sample_size_mean(1, 20, covariate_correlation=0.5) == pytest.approx(
        0.75 * sample_size_mean(1, 20), rel=0.001
    )


def test_impossible_requests():
    assert detectable_lift_rate(0.9, 10) is None
    for bad in ((0.6, 1.0), (0.0, 0.1), (0.1, 0.0)):
        with pytest.raises(ValueError):
            sample_size_rate(*bad)
    with pytest.raises(ValueError):
        sample_size_mean(0, 1)
    with pytest.raises(ValueError):
        days_needed(100, 2, 0)


def test_duration_is_whole_weeks():
    assert days_needed(1000, 2, 1000) == 7
    assert days_needed(8000, 2, 1000) == 21

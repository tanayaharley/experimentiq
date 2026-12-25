"""Check the statistics against known truth. Writes results/validation.json.

Each check simulates experiments where the right answer is known, runs the same functions the
analysis uses, and compares how often they are right with how often they claim to be.
"""

import json
from collections.abc import Callable
from math import sqrt
from typing import Any

import numpy as np
import numpy.typing as npt

from experimentiq.data import ROOT, load_hillstrom
from experimentiq.power import sample_size_mean, sample_size_rate
from experimentiq.stats import (
    Effect,
    Summary,
    adjust_p_values,
    compare_means,
    compare_rates,
    compare_with_cuped,
    sample_ratio_p_value,
)

RUNS = 10_000
Rng = np.random.Generator


def _share(hits: int, runs: int, target: float) -> dict[str, Any]:
    """Observed share with its simulation error. `ok` allows three standard errors."""
    error = sqrt(target * (1 - target) / runs)
    observed = hits / runs
    return {
        "observed": round(observed, 4), "target": target, "runs": runs,
        "ok": bool(abs(observed - target) <= 3 * error),
    }


def _repeat(experiment: Callable[[Rng], Effect], truth: float, true_lift: float | None,
            seed: int, runs: int) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    significant = covered = lift_covered = 0
    for _ in range(runs):
        e = experiment(rng)
        significant += e.p_value < e.alpha
        covered += e.ci_low <= truth <= e.ci_high
        if true_lift is not None and e.lift_low is not None and e.lift_high is not None:
            lift_covered += e.lift_low <= true_lift <= e.lift_high
    return {"significant": significant, "covered": covered, "lift_covered": lift_covered}


def rates(p0: float, p1: float, n: int) -> Callable[[Rng], Effect]:
    return lambda rng: compare_rates(int(rng.binomial(n, p0)), n, int(rng.binomial(n, p1)), n)


def _spend(rng: Rng, n: int, multiplier: float = 1.0) -> npt.NDArray[np.float64]:
    """Mostly zeros with a long right tail, like real revenue. Mean is 5 * multiplier."""
    return np.where(rng.random(n) < 0.1, rng.gamma(2.0, 25.0, n), 0.0) * multiplier


def means(multiplier: float, n: int) -> Callable[[Rng], Effect]:
    return lambda rng: compare_means(
        Summary.of(_spend(rng, n)), Summary.of(_spend(rng, n, multiplier))
    )


def cuped(effect: float, n: int, correlation: float) -> Callable[[Rng], Effect]:
    def experiment(rng: Rng) -> Effect:
        before = rng.normal(0, 1, (2, n))
        noise = rng.normal(0, sqrt(1 - correlation**2), (2, n))
        y = 10 + correlation * before + noise
        return compare_with_cuped(y[0], y[1] + effect, before[0], before[1])

    return experiment


def peeking(looks: int, n_per_look: int, seed: int, runs: int) -> float:
    """Share of no-effect experiments that look significant on at least one of several looks."""
    rng = np.random.default_rng(seed)
    fooled = 0
    for _ in range(runs):
        a = np.cumsum(rng.binomial(n_per_look, 0.1, looks))
        b = np.cumsum(rng.binomial(n_per_look, 0.1, looks))
        fooled += any(
            compare_rates(int(a[i]), n_per_look * (i + 1), int(b[i]), n_per_look * (i + 1)).p_value
            < 0.05
            for i in range(looks)
        )
    return fooled / runs


def real_control_split(seed: int, runs: int) -> dict[str, Any]:
    """Split customers who all got no email into random halves. Any 'effect' is false."""
    df = load_hillstrom()
    control = df[df["variant"] == "No E-Mail"]
    spend = control["spend"].to_numpy(dtype=float)
    before = control["history"].to_numpy(dtype=float)
    rng = np.random.default_rng(seed)
    half, plain, adjusted = len(spend) // 2, 0, 0
    for _ in range(runs):
        order = rng.permutation(len(spend))
        a, b = order[:half], order[half:]
        plain += compare_means(Summary.of(spend[a]), Summary.of(spend[b])).p_value < 0.05
        adjusted += compare_with_cuped(spend[a], spend[b], before[a], before[b]).p_value < 0.05
    return {
        "welch_false_positives": _share(plain, runs, 0.05),
        "cuped_false_positives": _share(adjusted, runs, 0.05),
    }


def family_error(seed: int, runs: int) -> dict[str, float]:
    """Four tests, none with an effect: how often does at least one look significant?"""
    p = np.random.default_rng(seed).random((runs, 4))
    return {
        "unadjusted": round(float((p.min(axis=1) < 0.05).mean()), 4),
        "holm": round(sum(min(adjust_p_values(list(row))) < 0.05 for row in p) / runs, 4),
    }


def validate(runs: int = RUNS, include_real_data: bool = True) -> dict[str, Any]:
    def false_positives(experiment: Callable[[Rng], Effect], seed: int) -> dict[str, Any]:
        return _share(int(_repeat(experiment, 0, None, seed, runs)["significant"]), runs, 0.05)

    def coverage(experiment: Callable[[Rng], Effect], truth: float, lift: float | None,
                 seed: int, key: str = "covered") -> dict[str, Any]:
        return _share(int(_repeat(experiment, truth, lift, seed, runs)[key]), runs, 0.95)

    n_rate, n_mean = sample_size_rate(0.10, 0.10), sample_size_mean(0.1, 1.0)
    n_cuped = sample_size_mean(0.1, 1.0, covariate_correlation=0.6)
    power_runs = {
        "rate": (rates(0.10, 0.11, n_rate), 21),
        "mean_with_cuped": (cuped(0.1, n_cuped, 0.6), 22),
    }
    rng = np.random.default_rng(41)
    srm = sum(
        sample_ratio_p_value([int(c := rng.binomial(20_000, 0.5)), 20_000 - int(c)], [1, 1]) < 0.001
        for _ in range(runs)
    )
    reduction = [cuped(0.1, 2_000, 0.6)(rng).variance_reduction or 0.0 for _ in range(500)]
    report: dict[str, Any] = {
        "false_positive_rate": {
            "rate": false_positives(rates(0.10, 0.10, 5_000), 1),
            "rare_rate": false_positives(rates(0.006, 0.006, 20_000), 2),
            "skewed_spend": false_positives(means(1.0, 5_000), 3),
            "cuped": false_positives(cuped(0.0, 1_000, 0.6), 4),
        },
        "interval_coverage": {
            "rate_difference": coverage(rates(0.10, 0.12, 5_000), 0.02, None, 11),
            "rare_rate_difference": coverage(rates(0.006, 0.009, 20_000), 0.003, None, 12),
            "skewed_spend_difference": coverage(means(1.2, 5_000), 1.0, None, 13),
            "cuped_difference": coverage(cuped(0.1, 1_000, 0.6), 0.1, None, 14),
            "rate_lift": coverage(rates(0.10, 0.12, 5_000), 0.02, 0.2, 15, "lift_covered"),
            "spend_lift": coverage(means(1.2, 5_000), 1.0, 0.2, 16, "lift_covered"),
        },
        "power_at_planned_size": {
            name: _share(int(_repeat(e, 0, None, seed, runs)["significant"]), runs, 0.8)
            for name, (e, seed) in power_runs.items()
        },
        "planned_sizes": {"rate": n_rate, "mean": n_mean, "mean_with_cuped": n_cuped},
        "cuped_variance_reduction": {
            "observed": round(float(np.mean(reduction)), 3), "theory": 0.36
        },
        "peeking_false_positive_rate": {
            f"{looks}_looks": round(peeking(looks, 500, 31, runs // 2), 4) for looks in (1, 5, 14)
        },
        "four_tests_any_false_positive": family_error(51, runs),
        "sample_ratio_false_alarms": {"observed": srm / runs, "target": 0.001, "runs": runs},
    }
    if include_real_data:
        report["real_control_group_split"] = real_control_split(61, runs // 2)
    return report


def main() -> None:
    report = validate()
    out = ROOT / "results" / "validation.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

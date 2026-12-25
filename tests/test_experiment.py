import numpy as np
import pandas as pd
import pytest

from experimentiq.data import synthetic_experiment
from experimentiq.experiment import Decision, Metric, Plan, analyze, compare_subgroups
from experimentiq.report import summarize


def frame(control=(1000, 100), treatment=(1000, 100), harm=(50, 50)):
    """Two groups given as (size, conversions), plus a complaint count per group."""
    parts = []
    for name, (n, wins), bad in (("A", control, harm[0]), ("B", treatment, harm[1])):
        parts.append(pd.DataFrame({
            "variant": name,
            "converted": np.arange(n) < wins,
            "complained": np.arange(n)[::-1] < bad,
        }))
    return pd.concat(parts).astype({"converted": int, "complained": int})


def plan(**changes):
    return Plan(**{"control": "A", "metrics": [Metric("converted")], **changes})


def decision(df, p):
    return analyze(df, p).arms[0].decision


GUARDED = [Metric("converted"), Metric("complained", "guardrail", higher_is_better=False)]


@pytest.mark.parametrize(
    ("df", "p", "expected"),
    [
        (frame(treatment=(1000, 160)), plan(), Decision.SHIP),
        (frame(treatment=(1000, 50)), plan(), Decision.DO_NOT_SHIP),
        (frame(treatment=(1000, 105)), plan(), Decision.INCONCLUSIVE),
        # broken split beats a great result
        (frame(treatment=(1300, 300)), plan(), Decision.INVESTIGATE),
        # harm beats a gain
        (frame(treatment=(1000, 160), harm=(50, 120)), plan(metrics=GUARDED),
         Decision.DO_NOT_SHIP),
        # fewer complaints is not harm
        (frame(treatment=(1000, 160), harm=(120, 50)), plan(metrics=GUARDED), Decision.SHIP),
        (frame(treatment=(1000, 160)), plan(planned_n_per_group=5000), Decision.KEEP_RUNNING),
        # real, but maybe too small to matter
        (frame(treatment=(1000, 160)), plan(minimum_worthwhile=0.05), Decision.INCONCLUSIVE),
        # certainly too small to matter
        (frame((9000, 900), (9000, 905)), plan(minimum_worthwhile=0.05), Decision.DO_NOT_SHIP),
        # lower is better
        (frame(treatment=(1000, 50)), plan(metrics=[Metric("converted", "primary", False)]),
         Decision.SHIP),
    ],
)
def test_decisions(df, p, expected):
    assert decision(df, p) is expected


def test_secondary_metrics_do_not_weaken_the_primary():
    df = frame(treatment=(1000, 130))
    alone = analyze(df, plan()).arms[0].primary.adjusted_p
    extra = [Metric("converted"), Metric("complained", "secondary")]
    assert analyze(df, plan(metrics=extra)).arms[0].primary.adjusted_p == alone


def test_several_variants_are_corrected():
    df = frame(treatment=(1000, 130))
    third = df[df["variant"] == "B"].assign(variant="C")
    two, three = analyze(df, plan()), analyze(pd.concat([df, third]), plan())
    assert three.arms[0].primary.adjusted_p == pytest.approx(2 * two.arms[0].primary.adjusted_p)


def test_two_winners_prompt_a_direct_comparison():
    df = frame(treatment=(1000, 160))
    third = df[df["variant"] == "B"].assign(variant="C")
    assert any("directly" in w for w in analyze(pd.concat([df, third]), plan()).warnings)
    assert not any("directly" in w for w in analyze(df, plan()).warnings)


def test_unequal_planned_split():
    df = frame((9000, 900), (1000, 100))
    assert decision(df, plan()) is Decision.INVESTIGATE
    assert decision(df, plan(expected_shares={"A": 0.9, "B": 0.1})) is Decision.INCONCLUSIVE


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda d: d.drop(columns="converted"), "Missing columns"),
        (lambda d: d.assign(converted=np.nan), "missing values"),
        (lambda d: d.assign(converted="yes"), "not numeric"),
        (lambda d: d[d["variant"] == "B"], "control group"),
    ],
)
def test_bad_data_is_explained(change, message):
    with pytest.raises(ValueError, match=message):
        analyze(change(frame()), plan())


def test_exactly_one_primary_metric():
    with pytest.raises(ValueError, match="one primary"):
        analyze(frame(), plan(metrics=[Metric("converted"), Metric("complained")]))


def test_pre_existing_difference_is_reported():
    df = frame()
    df["before"] = np.where(df["variant"] == "B", 1.0, 0.0) + np.tile(np.arange(1000) % 2, 2)
    assert any("before the experiment" in w
               for w in analyze(df, plan(balance_columns=["before"])).warnings)


def test_subgroups_compare_effects_with_each_other():
    strong, none = frame(treatment=(1000, 250)), frame()
    df = pd.concat([strong.assign(kind="new"), none.assign(kind="old")])
    result = compare_subgroups(df, plan(), "B", "kind", "converted")
    assert result.difference_p < 0.001
    with pytest.raises(ValueError):
        compare_subgroups(strong.assign(kind="new"), plan(), "B", "kind", "converted")


def test_synthetic_experiment_end_to_end():
    df = synthetic_experiment(n_per_group=60_000, lift=0.2)
    p = Plan("control", [Metric("revenue")], covariate="spend_before")
    analysis = analyze(df, p)
    effect = analysis.arms[0].primary.effect
    assert analysis.arms[0].decision is Decision.SHIP
    assert effect.lift_low < 0.2 < effect.lift_high
    assert "Ship" in summarize(analysis)

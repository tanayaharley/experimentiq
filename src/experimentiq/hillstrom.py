"""Run docs/analysis_plan.md on the Hillstrom data. Writes results/hillstrom.json."""

import json
from dataclasses import asdict
from typing import Any

from experimentiq.data import ROOT, load_hillstrom
from experimentiq.experiment import Metric, Plan, analyze, compare_subgroups, measure
from experimentiq.power import detectable_difference_mean, detectable_lift_rate
from experimentiq.report import format_p

PLAN = Plan(
    control="No E-Mail",
    metrics=[
        Metric("spend", "primary"),
        Metric("visit", "secondary"),
        Metric("conversion", "secondary"),
    ],
    covariate="history",
    balance_columns=["history", "recency"],
)


def run() -> dict[str, Any]:
    df = load_hillstrom()
    analysis = analyze(df, PLAN)
    control = df[df["variant"] == PLAN.control]
    n = min(analysis.counts.values())
    unadjusted = {
        arm.variant: asdict(
            measure(control, df[df["variant"] == arm.variant], "spend", PLAN.alpha)
        )
        for arm in analysis.arms
    }
    subgroup = compare_subgroups(df, PLAN, "Womens E-Mail", "womens", "spend", "history")
    return {
        "analysis": analysis.to_dict(),
        "primary_without_cuped": unadjusted,
        "exploratory_womens_email_by_past_womens_purchase": asdict(subgroup),
        # Not in the plan: added afterwards, because choosing between the emails needs it.
        "unplanned_mens_minus_womens_email": asdict(
            measure(
                df[df["variant"] == "Womens E-Mail"], df[df["variant"] == "Mens E-Mail"],
                "spend", PLAN.alpha, PLAN.covariate,
            )
        ),
        "sensitivity_at_80_percent_power": {
            "n_per_group": n,
            "spend_difference": detectable_difference_mean(float(control["spend"].std()), n),
            "visit_relative_lift": detectable_lift_rate(float(control["visit"].mean()), n),
            "conversion_relative_lift": detectable_lift_rate(
                float(control["conversion"].mean()), n
            ),
        },
    }


def write_memo(results: dict[str, Any]) -> str:
    """The business write-up. Every number is read from the results."""
    arms = {a["variant"]: a for a in results["analysis"]["arms"]}
    spend = {name: arm["metrics"][0] for name, arm in arms.items()}
    mens, womens = spend["Mens E-Mail"]["effect"], spend["Womens E-Mail"]["effect"]
    direct = results["unplanned_mens_minus_womens_email"]
    groups = results["exploratory_womens_email_by_past_womens_purchase"]
    counts = results["analysis"]["counts"]

    def per_thousand(e: dict[str, Any]) -> str:
        return (
            f"${1000 * e['difference']:,.0f} (${1000 * e['ci_low']:,.0f} to "
            f"${1000 * e['ci_high']:,.0f})"
        )

    rows = []
    for name, arm in arms.items():
        for m in arm["metrics"]:
            e = m["effect"]
            money = m["metric"]["column"] == "spend"
            before, after = (
                f"${v:.2f}" if money else f"{100 * v:.2f}%"
                for v in (e["control_mean"], e["treatment_mean"])
            )
            rows.append(
                f"| {name} | {m['metric']['column']} | {before} | "
                f"{after} | {e['lift']:+.0%} ({e['lift_low']:+.0%} to "
                f"{e['lift_high']:+.0%}) | {format_p(m['adjusted_p'])} |"
            )
    table = "\n".join(rows)
    favors = "the men's email earned more" if direct["ci_low"] > 0 else "neither is clearly better"
    return f"""# Decision memo: which email should we send?

**Recommendation: send the men's email.** It brought in {per_thousand(mens)} of extra sales per 1,000
customers over two weeks, compared with sending nothing. The women's email also worked, with
{per_thousand(womens)}. Ranges are 95% intervals.

## Evidence

{sum(counts.values()):,} past customers were randomly split into three equal groups.

| Email | Metric | No email | Email | Change (95% interval) | Adjusted p |
|---|---|---|---|---|---|
{table}

Sales use CUPED-adjusted averages. Visits and purchases are raw rates. P-values are Holm-adjusted; intervals
are not.

- **Can we trust the test?** Group sizes match an equal split
  (p = {results["analysis"]["sample_ratio_p"]:.2f}), and the groups looked alike beforehand.
- **Men's or women's email?** Compared directly, {favors}: {per_thousand(direct)} more per 1,000
  customers, p = {format_p(direct["p_value"])}. This comparison was **not in the original plan**, so confirm it
  with a follow-up test.

## Is it worth the cost?

The data has sales but no costs. As a cautious guide, use the low end of the range: the men's email pays off
if its total cost per customer is below ${mens["ci_low"]:.2f} **times your profit margin**. At a 30% margin,
chosen only as an example, that is ${0.3 * mens["ci_low"]:.2f}.

## What we do not know

- **Long-term effects.** Two weeks may capture purchases that would have happened later anyway.
- **Annoyance.** There is no unsubscribe or complaint data.
- **Who responds.** The women's email looked stronger for past buyers of women's items, but the difference
  between the two groups could be chance (p = {groups["difference_p"]:.2f}). Do not target on this yet.
- **Today's customers.** The data was published in 2008.

## Next step

Send the men's email while holding back a random 10% who get none. Track unsubscribes and 90-day sales, and
test the men's email against the women's.
"""


def main() -> None:
    results = run()
    out = ROOT / "results" / "hillstrom.json"
    out.write_text(json.dumps(results, indent=2) + "\n")
    memo = ROOT / "docs" / "decision_memo.md"
    memo.write_text(write_memo(results))
    print(f"Wrote {out.relative_to(ROOT)} and {memo.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

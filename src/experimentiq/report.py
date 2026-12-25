"""Plain-language summary of any analysis, as Markdown."""

from experimentiq.experiment import Analysis, Decision, MetricResult


def format_p(p: float) -> str:
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def format_value(result: MetricResult, value: float) -> str:
    """Rates as percentages, averages as plain numbers."""
    is_rate = result.effect.effect_size_name == "Cohen's h"
    return f"{100 * value:.2f}%" if is_rate else f"{value:,.3f}"


def format_lift(result: MetricResult) -> str:
    e = result.effect
    if e.lift is None or e.lift_low is None or e.lift_high is None:
        return "n/a"
    return f"{e.lift:+.1%} ({e.lift_low:+.1%} to {e.lift_high:+.1%})"


def summarize(analysis: Analysis) -> str:
    plan = analysis.plan
    lines = ["# Experiment summary", ""]
    for arm in analysis.arms:
        lines += [f"**{arm.variant}: {arm.decision}.** {arm.reason}", ""]
    lines += [
        f"| Variant | Metric | Role | {plan.control} | Variant value | "
        f"Change ({1 - plan.alpha:.0%} interval) | Adjusted p |",
        "|---|---|---|---|---|---|---|",
    ]
    for arm in analysis.arms:
        for r in arm.metrics:
            lines.append(
                f"| {arm.variant} | {r.metric.column} | {r.metric.role} | "
                f"{format_value(r, r.effect.control_mean)} | "
                f"{format_value(r, r.effect.treatment_mean)} | {format_lift(r)} | "
                f"{format_p(r.adjusted_p)} |"
            )
    counts = ", ".join(f"{name} {n:,}" for name, n in analysis.counts.items())
    lines += ["", f"- Group sizes: {counts} (split check p = {format_p(analysis.sample_ratio_p)})"]
    for arm in analysis.arms:
        reduction = arm.primary.effect.variance_reduction
        if reduction is not None:
            lines.append(f"- {arm.variant}: CUPED removed {reduction:.1%} of the variance")
    lines += [f"- Caution: {w}" for w in analysis.warnings]
    if any(a.decision is Decision.INVESTIGATE for a in analysis.arms):
        lines.append("- The numbers above are shown for debugging only.")
    return "\n".join(lines) + "\n"

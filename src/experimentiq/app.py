"""Streamlit dashboard: analyze a test, plan a test, and see why the statistics can be trusted."""

import json
from typing import Any

import pandas as pd
import streamlit as st

from experimentiq.charts import DARK, LIGHT, lift_chart, peeking_chart, power_chart
from experimentiq.data import HILLSTROM_PATH, ROOT, load_hillstrom, synthetic_experiment
from experimentiq.experiment import Analysis, Decision, Metric, Plan, analyze
from experimentiq.hillstrom import PLAN as HILLSTROM_PLAN
from experimentiq.power import days_needed, sample_size_mean, sample_size_rate
from experimentiq.report import format_lift, format_p, format_value, summarize

SYNTHETIC, HILLSTROM, UPLOAD = "Synthetic checkout test", "Hillstrom email test (real)", "Your CSV"
SYNTHETIC_PLAN = Plan(
    control="control",
    metrics=[
        Metric("revenue"), Metric("converted", "secondary"),
        Metric("support_contact", "guardrail", higher_is_better=False),
    ],
    covariate="spend_before", balance_columns=["spend_before"], planned_n_per_group=8000,
)
CHART: dict[str, Any] = {"theme": None, "width": "stretch", "config": {"displayModeBar": False}}


def choose_plan(df: pd.DataFrame) -> Plan | None:
    """Let the user describe an uploaded test."""
    numeric = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    groupable = [c for c in df.columns if 2 <= df[c].nunique() <= 10]
    if not groupable or not numeric:
        st.error("The file needs a group column with 2 to 10 values, and a numeric metric.")
        return None
    left, right = st.columns(2)
    variant = left.selectbox("Group column", groupable)
    control = right.selectbox("Control group", sorted(df[variant].astype(str).unique()))
    options = [c for c in numeric if c != variant]
    if not options:
        st.error("The file needs at least one numeric metric besides the group column.")
        return None
    primary = left.selectbox("Primary metric", options)
    others = [c for c in options if c != primary]
    better = right.radio("A better value is", ["Higher", "Lower"], horizontal=True)
    secondary = left.multiselect("Secondary metrics", others)
    guardrails = right.multiselect(
        "Guardrails that must not go up", [c for c in others if c not in secondary]
    )
    covariate = left.selectbox(
        "Same customer's behavior before the test (CUPED)", ["None", *others],
        help="Only use something measured before the test began. Anything later biases the result.",
    )
    planned = right.number_input("Planned customers per group (0 = not planned)", 0, step=1000)
    return Plan(
        control=control, variant_column=variant,
        metrics=[
            Metric(primary, "primary", better == "Higher"),
            *(Metric(c, "secondary") for c in secondary),
            *(Metric(c, "guardrail", higher_is_better=False) for c in guardrails),
        ],
        covariate=None if covariate == "None" else covariate,
        planned_n_per_group=int(planned) or None,
    )


def show(analysis: Analysis) -> None:
    for arm in analysis.arms:
        text = f"**{arm.variant}: {arm.decision}.** {arm.reason}"
        if arm.decision is Decision.SHIP:
            st.success(text, icon="✅")
        elif arm.decision is Decision.INCONCLUSIVE or arm.decision is Decision.KEEP_RUNNING:
            st.info(text, icon="⏳")
        else:
            st.error(text, icon="⛔")

    level = f"{1 - analysis.plan.alpha:.0%}"
    st.subheader(f"Change against {analysis.plan.control}, with {level} intervals")
    st.plotly_chart(lift_chart(analysis, theme), **CHART)
    if len(analysis.arms) > len(theme.series):
        st.caption(f"The chart shows the first {len(theme.series)} variants. The table has all.")
    st.dataframe(
        [
            {
                "Variant": arm.variant, "Metric": r.metric.column, "Role": r.metric.role,
                analysis.plan.control: format_value(r, r.effect.control_mean),
                "Variant value": format_value(r, r.effect.treatment_mean),
                "Change (interval)": format_lift(r), "Adjusted p": format_p(r.adjusted_p),
                "Effect size": f"{r.effect.effect_size:.3f} ({r.effect.effect_size_name})",
                "Test": r.effect.test,
            }
            for arm in analysis.arms for r in arm.metrics
        ],
        hide_index=True,
    )
    st.subheader("Can this test be trusted?")
    ok = analysis.sample_ratio_p >= 0.001
    st.markdown(
        f"- {'✅' if ok else '⛔'} **Split:** "
        + ", ".join(f"{name} {n:,}" for name, n in analysis.counts.items())
        + f" (p = {format_p(analysis.sample_ratio_p)})"
    )
    for arm in analysis.arms:
        if (reduction := arm.primary.effect.variance_reduction) is not None:
            st.markdown(f"- **CUPED, {arm.variant}:** removed {reduction:.1%} of the variance")
    for warning in analysis.warnings:
        st.markdown(f"- ⚠️ {warning}")
    st.download_button("Download summary", summarize(analysis), "experiment_summary.md")


def analyze_tab() -> None:
    sources = [SYNTHETIC, *([HILLSTROM] if HILLSTROM_PATH.exists() else []), UPLOAD]
    source = st.radio("Data", sources, horizontal=True)
    if source == SYNTHETIC:
        st.caption(
            "Simulated: the new checkout truly raises conversion by 10%, but this test is too "
            "small to prove it. That is what an underpowered test looks like."
        )
        df, plan = synthetic_experiment(), SYNTHETIC_PLAN
    elif source == HILLSTROM:
        st.caption("64,000 customers, analyzed exactly as planned in docs/analysis_plan.md.")
        df, plan = load_hillstrom(), HILLSTROM_PLAN
    else:
        file = st.file_uploader("One row per customer", type="csv")
        if file is None:
            return
        try:
            df = pd.read_csv(file)
        except (ValueError, UnicodeDecodeError) as exc:
            st.error(f"Could not read this file: {exc}")
            return
        chosen = choose_plan(df)
        if chosen is None:
            return
        plan = chosen
        df = df.astype({plan.variant_column: str})
    try:
        show(analyze(df, plan))
    except ValueError as exc:
        st.error(str(exc))


def plan_tab() -> None:
    left, right = st.columns(2)
    kind = left.radio("Metric type", ["Rate (converted or not)", "Average (such as revenue)"])
    power = right.slider("Power: chance of detecting a real effect", 0.5, 0.95, 0.8, 0.05)
    alpha = right.select_slider("Significance level", [0.01, 0.05, 0.10], 0.05)
    traffic = left.number_input("Customers per day, all groups", 1, value=2000, step=100)
    groups = int(right.number_input("Groups, including control", 2, 10, 2))
    if kind.startswith("Rate"):
        baseline = left.number_input("Current rate (%)", 0.01, 99.0, 5.0) / 100
        lift = left.number_input("Smallest change worth detecting (relative %)", 0.1, value=10.0)
        try:
            n = sample_size_rate(baseline, lift / 100, alpha, power)
        except ValueError as exc:
            st.error(str(exc))
            return
    else:
        spread = left.number_input("Standard deviation", 0.01, value=50.0)
        change = left.number_input("Smallest change worth detecting", 0.01, value=1.0)
        correlation = right.slider("Correlation with pre-test behavior (CUPED)", 0.0, 0.95, 0.0)
        n = sample_size_mean(change, spread, alpha, power, correlation)
    days = days_needed(n, groups, int(traffic))
    a, b, c = st.columns(3)
    a.metric("Customers per group", f"{n:,}")
    b.metric("Customers in total", f"{n * groups:,}")
    c.metric("Run for", f"{days} days")
    if groups > 2:
        st.caption("With several variants, corrected tests need somewhat more customers than this.")
    if kind.startswith("Rate"):
        st.plotly_chart(power_chart(baseline, lift / 100, n, alpha, power, theme), **CHART)


def trust_tab() -> None:
    path = ROOT / "results" / "validation.json"
    if not path.exists():
        st.info("Run `make validate` to create the validation results.")
        return
    report = json.loads(path.read_text())
    st.markdown(
        "Each number comes from thousands of simulated tests where the true answer is known, "
        "run through the same code as the Analyze tab."
    )
    names = {
        "false_positive_rate": "False positives when nothing changed",
        "real_control_group_split": "False positives on real customers",
        "interval_coverage": "Intervals containing the true effect",
        "power_at_planned_size": "Real effects detected at the planned size",
    }
    st.dataframe(
        [
            {"Check": title, "Case": case.replace("_", " "), "Observed": f"{r['observed']:.1%}",
             "Expected": f"{r['target']:.0%}", "Result": "✅" if r["ok"] else "⛔"}
            for key, title in names.items() if key in report
            for case, r in report[key].items()
        ],
        hide_index=True,
    )
    st.subheader("Why you should not peek")
    st.markdown(
        "False positives if you stop the first time a no-effect test looks significant. "
        "The dashed line is the promised 5%."
    )
    peeks = report["peeking_false_positive_rate"]
    st.plotly_chart(
        peeking_chart([int(k.split("_")[0]) for k in peeks], list(peeks.values()), theme), **CHART
    )


st.set_page_config(page_title="ExperimentIQ", page_icon="🧪", layout="wide")
theme = DARK if st.context.theme.type == "dark" else LIGHT
st.title("ExperimentIQ")
st.caption("Did the change work, can you trust the answer, and what should you do?")
tabs = st.tabs(["Analyze a test", "Plan a test", "Why trust it?"])
for tab, render in zip(tabs, (analyze_tab, plan_tab, trust_tab), strict=True):
    with tab:
        render()

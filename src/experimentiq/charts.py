"""Plotly figures. Colors come from one validated palette with separate light and dark steps."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import plotly.graph_objects as go

from experimentiq.experiment import Analysis
from experimentiq.power import power_rate
from experimentiq.report import format_lift, format_p


@dataclass(frozen=True)
class Theme:
    surface: str
    ink: str
    muted: str
    grid: str
    series: tuple[str, ...]


LIGHT = Theme("#ffffff", "#191919", "#666666", "#e6e6e6", ("#257de0", "#f47230", "#00b894"))
DARK = Theme("#191919", "#efefef", "#9c9c9c", "#333333", ("#338ced", "#e76624", "#00a888"))


def _style(figure: go.Figure, theme: Theme, height: int) -> go.Figure:
    axis: dict[str, Any] = {
        "gridcolor": theme.grid, "zeroline": False, "linecolor": theme.grid,
        "tickfont": {"color": theme.muted}, "title_font": {"color": theme.muted},
    }
    figure.update_layout(
        height=height, paper_bgcolor=theme.surface, plot_bgcolor=theme.surface,
        font={"color": theme.ink, "size": 14}, margin={"l": 10, "r": 30, "t": 40, "b": 50},
        legend={"orientation": "h", "y": 1.02, "yanchor": "bottom", "x": 0, "title": None},
        hoverlabel={"bgcolor": theme.surface, "font": {"color": theme.ink}},
    )
    figure.update_xaxes(**axis)
    figure.update_yaxes(**axis, automargin=True)
    return figure


def lift_chart(analysis: Analysis, theme: Theme) -> go.Figure:
    """Relative change per metric with its interval. Crossing zero means unproven."""
    figure = go.Figure()
    metrics = [m.column for m in analysis.plan.metrics]
    n = len(analysis.arms)
    for i, arm in enumerate(analysis.arms[: len(theme.series)]):
        shown = [r for r in arm.metrics if r.effect.lift is not None]
        x = [100 * (r.effect.lift or 0) for r in shown]
        # Offset arms vertically so their intervals never sit on top of each other.
        y = [-metrics.index(r.metric.column) - (i - (n - 1) / 2) * 0.22 for r in shown]
        figure.add_scatter(
            x=x, y=y, mode="markers", name=arm.variant,
            marker={"size": 11, "color": theme.series[i],
                    "line": {"width": 2, "color": theme.surface}},
            error_x={
                "type": "data", "symmetric": False, "thickness": 2, "width": 0,
                "color": theme.series[i],
                "array": [100 * (r.effect.lift_high or 0) - v
                          for r, v in zip(shown, x, strict=True)],
                "arrayminus": [v - 100 * (r.effect.lift_low or 0)
                               for r, v in zip(shown, x, strict=True)],
            },
            customdata=[[r.metric.column, format_lift(r), format_p(r.adjusted_p)] for r in shown],
            hovertemplate="%{customdata[0]}: %{customdata[1]}<br>adjusted p %{customdata[2]}",
        )
    figure.add_vline(x=0, line={"color": theme.muted, "width": 1.5, "dash": "6px,4px"})
    figure.update_yaxes(
        tickvals=[-i for i in range(len(metrics))], ticktext=metrics, showgrid=False,
        range=[-len(metrics) + 0.4, 0.6],
    )
    figure.update_xaxes(title=f"Change against {analysis.plan.control} (%)", ticksuffix="%")
    figure.update_layout(showlegend=n > 1)
    return _style(figure, theme, 150 + 80 * len(metrics))


def power_chart(
    baseline: float, lift: float, planned_n: int, alpha: float, power: float, theme: Theme
) -> go.Figure:
    """Chance of detecting the chosen lift as the groups grow."""
    sizes = [max(2, round(planned_n * k / 40)) for k in range(1, 81)]
    chances = [100 * power_rate(baseline, lift, n, alpha) for n in sizes]
    figure = go.Figure()
    figure.add_scatter(
        x=sizes, y=chances, mode="lines", line={"width": 2, "color": theme.series[0]},
        hovertemplate="%{x:,} per group: %{y:.0f}% chance<extra></extra>",
    )
    figure.add_scatter(
        x=[planned_n], y=[100 * power], mode="markers+text", text=[f"{planned_n:,} per group"],
        textposition="bottom right", textfont={"color": theme.ink}, cliponaxis=False,
        marker={"size": 11, "color": theme.series[0], "line": {"width": 2, "color": theme.surface}},
        hoverinfo="skip",
    )
    figure.update_xaxes(title="Customers per group", tickformat=",", showgrid=False)
    figure.update_yaxes(title="Chance of detecting it", ticksuffix="%", range=[0, 103])
    figure.update_layout(showlegend=False, hovermode="x")
    return _style(figure, theme, 360)


def peeking_chart(looks: Sequence[int], rates: Sequence[float], theme: Theme) -> go.Figure:
    """False positive rate by how many times the results were checked."""
    names = [f"{n} look" + ("s" if n > 1 else "") for n in looks]
    figure = go.Figure(go.Bar(
        x=names, y=[100 * r for r in rates], width=0.12,
        marker={"color": theme.series[0], "cornerradius": 4},
        hovertemplate="%{x}: %{y:.1f}% false positives<extra></extra>",
    ))
    figure.add_hline(
        y=5, line={"color": theme.muted, "width": 1.5, "dash": "6px,4px"},
    )
    for name, rate in zip(names, rates, strict=True):  # a filled label stays legible on the line
        figure.add_annotation(
            x=name, y=100 * rate, text=f"{100 * rate:.0f}%", showarrow=False, yshift=14,
            bgcolor=theme.surface, font={"color": theme.ink},
        )
    figure.update_yaxes(title="False positives", ticksuffix="%", rangemode="tozero")
    figure.update_xaxes(showgrid=False)
    return _style(figure, theme, 340)

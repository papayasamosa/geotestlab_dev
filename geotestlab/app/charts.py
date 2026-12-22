"""Plotly figure builders for the app (pure; no Streamlit).

One visual system for every chart: transparent background, hairline solid gridlines,
2px lines, a fixed colour per series identity (never by rank), one y-axis.
Render with ``st.plotly_chart(fig, theme=None)`` so these settings stand.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
import plotly.graph_objects as go

# The Ancestry dashboard standard's chart colours: green is the main series, charcoal the
# comparison, grey is context; groups take green, teal, orange in that fixed order.
GREEN = "#9CBE3C"
TEAL = "#00749E"
ORANGE = "#F78E1E"
CHARCOAL = "#4A4A4A"
CONTEXT = "#C9C6BA"
GOOD, FAIR, POOR = "#328800", "#C08A1C", "#BE3030"  # signals: always with a word beside them
INK = "#262626"
INK_2 = "#666666"
GRID = "#ECEAE1"
AXIS = "#BDBAB0"
SURFACE = "#FFFFFF"
SHADE = "rgba(56, 54, 45, 0.07)"
SHADE_LIGHT = "rgba(56, 54, 45, 0.035)"

METHOD_COLORS = {"matched": GREEN, "data_optimised": TEAL, "data_optimised_excl": ORANGE}
FONT = '"Source Sans", "Source Sans 3", "Segoe UI", sans-serif'


def _rgba(hex_colour: str, alpha: float) -> str:
    h = hex_colour.lstrip("#")
    r, g, b = (int(h[i : i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r}, {g}, {b}, {alpha})"


def _style(
    fig: go.Figure, *, height: int = 380, y_title=None, x_title=None, left: int = 76, top: int = 44
) -> go.Figure:
    # Explicit margins: Plotly's automargin isn't reliable inside st.plotly_chart,
    # and tick labels / axis titles get clipped without room reserved for them.
    fig.update_layout(
        height=height,
        margin=dict(l=left, r=24, t=top, b=60 if x_title else 36),
        font=dict(family=FONT, size=13, color=INK_2),
        # Transparent: the chart sits in a white card.
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            title=None,
            font=dict(color=INK_2),
        ),
        hoverlabel=dict(bgcolor="white", bordercolor=AXIS, font=dict(color=INK, family=FONT)),
    )
    fig.update_xaxes(
        showgrid=False,
        showline=True,
        linecolor=AXIS,
        ticks="outside",
        tickcolor=AXIS,
        title=dict(text=x_title, font=dict(size=13, color=INK_2)),
        zeroline=False,
        automargin=True,
    )
    fig.update_yaxes(
        showgrid=True,
        gridcolor=GRID,
        gridwidth=1,
        showline=False,
        zeroline=False,
        title=dict(text=y_title, font=dict(size=13, color=INK_2)),
        automargin=True,
    )
    return fig


def _period_shading(fig: go.Figure, frame: pd.DataFrame) -> None:
    for period, fill, label in (
        ("Test", SHADE, "Test period"),
        ("Post-test", SHADE_LIGHT, "Post-test"),
    ):
        dates = frame.loc[frame["Period"] == period, "Date"]
        if dates.empty:
            continue
        fig.add_vrect(
            x0=dates.min(),
            x1=dates.max(),
            fillcolor=fill,
            line_width=0,
            layer="below",
            annotation_text=label,
            annotation_position="top left",
            annotation_font=dict(color=INK_2, size=12),
        )


def fit_chart(frame: pd.DataFrame, y_title: str, indexed: bool = False) -> go.Figure:
    """Actual vs counterfactual over time, with the test/post periods shaded.

    ``frame`` comes from ``analysis_flow.series_frame``.
    """
    data = frame.copy()
    if indexed:
        base = data.loc[data["Period"] == "Pre-period", "Actual"].mean()
        if base and np.isfinite(base) and base != 0:
            for col in ("Actual", "Counterfactual"):
                data[col] = data[col] / base * 100
            y_title = f"{y_title} (index, pre-period average = 100)"
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=data["Date"],
            y=data["Actual"],
            name="Actual (test regions)",
            mode="lines",
            line=dict(color=GREEN, width=2.5),
            hovertemplate="%{y:,.0f}<extra>Actual</extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=data["Date"],
            y=data["Counterfactual"],
            name="Predicted from controls",
            mode="lines",
            line=dict(color=CHARCOAL, width=2, dash="dash"),
            hovertemplate="%{y:,.0f}<extra>Predicted</extra>",
        )
    )
    _period_shading(fig, data)
    fig.update_layout(hovermode="x unified")
    fig = _style(fig, y_title=y_title)
    fig.update_yaxes(tickformat=",")
    return fig


def bayes_fit_chart(bayes: Mapping, y_title: str) -> go.Figure:
    """Bayesian TBR actual vs counterfactual with its 94% intervals."""
    pre = pd.to_datetime(pd.Series(list(bayes["pre_dates"])))
    test = pd.to_datetime(pd.Series(list(bayes["test_dates"])))
    post = (
        pd.to_datetime(pd.Series(list(bayes["post_dates"])))
        if bayes.get("post_dates") is not None
        else pd.Series(dtype="datetime64[ns]")
    )
    dates = pd.concat([pre, test, post], ignore_index=True)
    actual = list(bayes["y_pre"]) + list(bayes["y_test_actual"])
    pred = list(bayes["y_pred_pre_mean"]) + list(bayes["y_pred_test_mean"])
    if len(post):
        actual += list(bayes["y_post_actual"])
        pred += list(bayes["y_pred_post_mean"])
    after_dates = pd.concat([test, post], ignore_index=True)
    after_lo = list(bayes["test_lower_pi"]) + (list(bayes["post_lower_pi"]) if len(post) else [])
    after_hi = list(bayes["test_upper_pi"]) + (list(bayes["post_upper_pi"]) if len(post) else [])

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=pre,
            y=list(bayes["pre_upper_mean_hdi"]),
            mode="lines",
            line=dict(width=0),
            showlegend=False,
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=pre,
            y=list(bayes["pre_lower_mean_hdi"]),
            mode="lines",
            line=dict(width=0),
            fill="tonexty",
            fillcolor=_rgba(CHARCOAL, 0.09),
            name="94% interval, fitted mean",
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=after_dates,
            y=after_hi,
            mode="lines",
            line=dict(width=0),
            showlegend=False,
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=after_dates,
            y=after_lo,
            mode="lines",
            line=dict(width=0),
            fill="tonexty",
            fillcolor=_rgba(CHARCOAL, 0.17),
            name="94% range if no test",
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=actual,
            name="Actual (test regions)",
            mode="lines",
            line=dict(color=GREEN, width=2.5),
            hovertemplate="%{y:,.0f}<extra>Actual</extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=pred,
            name="Counterfactual (mean)",
            mode="lines",
            line=dict(color=CHARCOAL, width=2, dash="dash"),
            hovertemplate="%{y:,.0f}<extra>Counterfactual</extra>",
        )
    )
    frame = pd.DataFrame(
        {
            "Date": pd.concat([test, post], ignore_index=True),
            "Period": ["Test"] * len(test) + ["Post-test"] * len(post),
        }
    )
    _period_shading(fig, frame)
    fig.update_layout(hovermode="x unified")
    fig = _style(fig, y_title=y_title)
    fig.update_yaxes(tickformat=",")
    return fig


def balance_chart(table: pd.DataFrame, good: float, high: float) -> go.Figure:
    """Absolute standardised mean difference per feature (lower = better balanced)."""
    data = table.dropna(subset=["Abs SMD"]).sort_values("Abs SMD")
    colours = [GOOD if v < good else FAIR if v < high else POOR for v in data["Abs SMD"]]
    words = ["good" if v < good else "moderate" if v < high else "poor" for v in data["Abs SMD"]]
    fig = go.Figure(
        go.Scatter(
            x=data["Abs SMD"],
            y=data["Feature"],
            mode="markers",
            marker=dict(color=colours, size=11, line=dict(color=SURFACE, width=2)),
            customdata=words,
            hovertemplate="%{y}: %{x:.3f} (%{customdata})<extra></extra>",
            showlegend=False,
        )
    )
    for x, label in ((good, f"good below {good:g}"), (high, f"poor from {high:g}")):
        fig.add_vline(
            x=x,
            line=dict(color=AXIS, width=1, dash="dot"),
            annotation_text=label,
            annotation_position="top",
            annotation_font=dict(color=INK_2, size=11),
        )
    height = max(260, 26 * len(data) + 100)
    longest = max((len(str(f)) for f in data["Feature"]), default=10)
    fig = _style(
        fig,
        height=height,
        top=26,
        x_title="Absolute standardised mean difference",
        left=int(min(300, 7 * longest + 24)),
    )
    fig.update_yaxes(showgrid=False, type="category", tickfont=dict(color=INK_2))
    fig.update_xaxes(showgrid=True, gridcolor=GRID, rangemode="tozero")
    return fig


def size_curve_chart(curve: Sequence[Mapping], best_n: int | None) -> go.Figure:
    data = pd.DataFrame(curve)
    fig = go.Figure(
        go.Scatter(
            x=data["controls"],
            y=data["weighted_structural_distance"],
            mode="lines+markers",
            line=dict(color=GREEN, width=2.5),
            marker=dict(size=8, color=GREEN),
            hovertemplate="%{x} controls: %{y:.3f}<extra></extra>",
            showlegend=False,
        )
    )
    if best_n is not None:
        fig.add_vline(
            x=best_n,
            line=dict(color=INK_2, width=1, dash="dot"),
            annotation_text=f"chosen: {best_n}",
            annotation_position="top",
            annotation_font=dict(color=INK_2, size=11),
        )
    fig = _style(
        fig,
        height=300,
        top=26,
        x_title="Number of control regions",
        y_title="Weighted structural distance",
    )
    fig.update_yaxes(tickformat=".2f")
    return fig


def power_chart(
    curves: Mapping[str, pd.DataFrame], labels: Mapping[str, str], column: str, target: float
) -> go.Figure:
    fig = go.Figure()
    for key, curve in curves.items():
        fig.add_trace(
            go.Scatter(
                x=curve["effect_pct"],
                y=curve[column],
                name=labels.get(key, key),
                mode="lines",
                line=dict(color=METHOD_COLORS.get(key, GREEN), width=2.5),
                hovertemplate="%{x:.1f}% effect: %{y:.0%} chance<extra>"
                + labels.get(key, key)
                + "</extra>",
            )
        )
    fig.add_hline(
        y=target,
        line=dict(color=AXIS, width=1, dash="dot"),
        annotation_text=f"{target:.0%} — reliable detection",
        annotation_position="bottom right",
        annotation_font=dict(color=INK_2, size=11),
    )
    fig = _style(
        fig, height=340, x_title="True effect size (%)", y_title="Chance the test detects it"
    )
    fig.update_yaxes(tickformat=".0%", range=[0, 1.02])
    return fig


def placebo_chart(placebo_pcts: Sequence[float], observed_pct: float | None) -> go.Figure:
    """Where the observed uplift sits among the fake-test (placebo) uplifts."""
    values = [float(v) for v in placebo_pcts if v is not None and np.isfinite(v)]
    fig = go.Figure(
        go.Histogram(
            x=values,
            marker=dict(color=CONTEXT, line=dict(color=SURFACE, width=2)),
            nbinsx=min(30, max(8, len(values) // 2)),
            name="Fake tests (no campaign)",
            hovertemplate="%{x}: %{y} window(s)<extra></extra>",
        )
    )
    if observed_pct is not None and np.isfinite(observed_pct):
        fig.add_vline(
            x=observed_pct,
            line=dict(color=GOOD, width=3),
            annotation_text=f"<b>Your test: {observed_pct:+.1f}%</b>",
            annotation_position="top",
            annotation_font=dict(color=INK, size=12),
        )
    fig.add_vline(x=0, line=dict(color=AXIS, width=1))
    fig = _style(
        fig,
        height=300,
        top=30,
        x_title="Uplift measured in a window with no campaign (%)",
        y_title="Fake tests",
    )
    fig.update_layout(showlegend=False, bargap=0.05)
    return fig


def posterior_chart(samples: Sequence[float], mean: float, lower: float, upper: float) -> go.Figure:
    fig = go.Figure(
        go.Histogram(
            x=list(samples),
            nbinsx=50,
            marker=dict(color=GREEN, line=dict(color=SURFACE, width=1)),
            hovertemplate="%{x:,.0f}: %{y} draws<extra></extra>",
            showlegend=False,
        )
    )
    fig.add_vrect(
        x0=lower,
        x1=upper,
        fillcolor=SHADE,
        line_width=0,
        layer="below",
        annotation_text="94% range",
        annotation_position="top left",
        annotation_font=dict(color=INK_2, size=11),
    )
    fig.add_vline(x=0, line=dict(color=AXIS, width=1))
    fig.add_vline(
        x=mean,
        line=dict(color=INK, width=2),
        annotation_text=f"<b>Average {mean:+,.0f}</b>",
        annotation_position="top",
        annotation_font=dict(color=INK, size=12),
    )
    fig = _style(
        fig,
        height=300,
        top=30,
        x_title="Extra KPI over the test period",
        y_title="Model estimates",
    )
    fig.update_layout(bargap=0.02)
    return fig

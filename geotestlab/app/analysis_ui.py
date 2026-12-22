"""Shared building blocks for the Validate and Measure-impact tabs."""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd
import streamlit as st

from geotestlab.app import charts, ui
from geotestlab.app.analysis_flow import (
    METHOD_HELP,
    METHOD_LABELS,
    POWER_TARGET,
    AnalysisFrame,
    MethodRun,
    comparison_table,
    compute_power_curve,
    find_mde,
    folds_table,
    n_valid,
    number,
    p_value_text,
    series_frame,
    xlsx_bytes,
)
from geotestlab.app.sidebar import AppContext


def prerequisites(ctx: AppContext, key: str) -> AnalysisFrame | None:
    """Return the mapped KPI frame, or explain what's missing and return None."""
    if not ctx.match_ok:
        ui.need(
            "First choose your test and control groups (or load a design file).",
            ui.TAB_DESIGN,
            key=f"{key}_need_design",
        )
        return None
    if ctx.kpi is None:
        ui.need("Upload your KPI file in the sidebar (section 1) to continue.")
        return None
    frame = ctx.analysis_frame()
    if frame is None or frame.agg_df.empty:
        st.error(
            "None of the KPI file's regions could be matched to the regions in your design. "
            "Check that the file is for the same market and geography (sidebar → Data checks)."
        )
        return None
    return frame


def coverage_ok(ctx: AppContext, frame: AnalysisFrame) -> bool:
    covered = set(frame.covered)
    missing_test = [r for r in ctx.match["test_regions"] if r not in covered]
    missing_ctrl = [r for r in ctx.match["control_regions"] if r not in covered]
    if missing_test:
        st.error(
            f"{len(missing_test)} test region(s) have no KPI data for {ctx.metric}: "
            + ", ".join(missing_test[:12])
            + ("…" if len(missing_test) > 12 else "")
            + ". Every test region needs data — check region names in the KPI file."
        )
        return False
    if missing_ctrl:
        st.warning(
            f"{len(missing_ctrl)} control region(s) have no KPI data and will be skipped: "
            + ", ".join(missing_ctrl[:12])
            + ("…" if len(missing_ctrl) > 12 else "")
        )
    if len(missing_ctrl) == len(ctx.match["control_regions"]):
        st.error(
            "None of the control regions have KPI data, so there is nothing to compare against."
        )
        return False
    return True


def context_line(ctx: AppContext, frame: AnalysisFrame) -> None:
    m = ctx.match
    st.caption(
        f"**{ctx.metric}** · {ctx.frequency} · {len(m['test_regions'])} test vs "
        f"{len(m['control_regions'])} control regions · data {ui.fmt_range(frame.dates[0], frame.dates[-1])}"
        + (f" · {len(ctx.excluded)} date(s) excluded" if ctx.excluded else "")
    )


def signature(ctx: AppContext, **settings) -> dict:
    return {
        "kpi": ctx.kpi.sha256 if ctx.kpi else None,
        "metric": ctx.metric,
        "frequency": ctx.frequency,
        "excluded": ctx.excluded_iso(),
        "test": tuple(sorted(ctx.match["test_regions"])),
        "control": tuple(sorted(ctx.match["control_regions"])),
        **{k: (v.isoformat() if hasattr(v, "isoformat") else v) for k, v in settings.items()},
    }


def run_messages(runs: Sequence[MethodRun]) -> None:
    for run in runs:
        if run.blockers or run.insufficient or run.errors:
            st.error(
                f"**{run.label}:** "
                + " ".join(run.blockers + run.errors)
                + (" Not enough history to fit this model." if run.insufficient else "")
            )
    warnings = [f"**{r.label}:** {w}" for r in runs for w in r.warnings]
    if warnings:
        with st.expander(f"Model notes ({len(warnings)})", icon=":material/info:"):
            for w in warnings:
                st.warning(w)


# ---------------------------------------------------------------------------
# Cards
# ---------------------------------------------------------------------------
def _card_header(run: MethodRun) -> None:
    st.markdown(f"#### {run.label}", help=METHOD_HELP[run.key])
    ui.rating_badge(run.result.get("counterfactual_reliability"))
    st.caption(run.result.get("reliability_drivers") or "")


def _mde(res: dict) -> float | None:
    return find_mde(compute_power_curve(res.get("placebo_uplift_pcts")), "power_lift", POWER_TARGET)


def validation_cards(runs: Sequence[MethodRun]) -> None:
    ok = [r for r in runs if r.ok]
    cols = st.columns(max(len(ok), 1))
    for col, run in zip(cols, ok):
        res = run.result
        with col, ui.card(f"validation_{run.key}"):
            _card_header(run)
            a, b = st.columns(2)
            a.metric(
                "Prediction error",
                ui.fmt_pct(res.get("holdout_smape_mean")),
                help="Average error when predicting held-out history (rolling-origin sMAPE). "
                "10% or less is good; above 15% is high.",
            )
            b.metric(
                "Bias",
                ui.fmt_pct(res.get("rolling_bias_pct_mean"), signed=True),
                help="Does the model systematically over- (+) or under- (−) predict? "
                "Within ±5% is good.",
            )
            lo, hi = (
                number(res.get("placebo_range_lower_pct")),
                number(res.get("placebo_range_upper_pct")),
            )
            a.metric(
                "Noise band",
                f"{lo:+.1f}% to {hi:+.1f}%" if lo is not None and hi is not None else "—",
                help="Uplift measured in 95% of fake tests where nothing happened. A real "
                "effect needs to land clearly outside this band.",
            )
            mde = _mde(res)
            b.metric(
                "Detectable uplift",
                f"+{mde:.1f}%" if mde is not None else "> +30%",
                help="Smallest true uplift this design catches 80% of the time "
                "(empirical, from the fake tests).",
            )
            st.caption(
                f"{res['n_selected']} of {res['n_candidates']} controls used · "
                f"{len(res.get('placebos') or [])} fake tests"
            )


def impact_verdict(res: dict) -> tuple[str, str, str]:
    """(colour, icon, sentence) summarising the observed uplift vs fake tests."""
    p = number(res.get("placebo_p_value_two_sided"))
    pct = number(res.get("uplift_pct"))
    if p is None or n_valid(res.get("placebo_uplift_pcts")) < 5 or pct is None:
        return (
            "gray",
            ":material/help:",
            "Not enough fake-test windows to judge whether this is unusual.",
        )
    direction = "uplift" if pct > 0 else "decline"
    shown = p_value_text(res, 2)
    p_phrase = f"p {shown}" if shown.startswith("<") else f"p = {shown}"
    if p <= 0.05:
        colour = "green" if pct > 0 else "red"
        return (
            colour,
            ":material/check_circle:",
            f"Larger than normal variation — this {direction} is unlikely to be noise ({p_phrase}).",
        )
    if p <= 0.10:
        return (
            "orange",
            ":material/warning:",
            (
                f"Directionally up, with weak evidence that it's real ({p_phrase})."
                if pct > 0
                else f"Borderline — weak evidence of a real {direction} ({p_phrase})."
            ),
        )
    return (
        "gray",
        ":material/remove:",
        (
            f"Directionally up, but not significant: within normal variation ({p_phrase})."
            if pct > 0
            else f"Within normal variation — can't be told apart from noise ({p_phrase})."
        ),
    )


def impact_cards(runs: Sequence[MethodRun]) -> None:
    ok = [r for r in runs if r.ok]
    cols = st.columns(max(len(ok), 1))
    for col, run in zip(cols, ok):
        res = run.result
        with col, ui.card(f"impact_{run.key}"):
            _card_header(run)
            a, b = st.columns(2)
            a.metric(
                "Measured uplift",
                ui.fmt_pct(res.get("uplift_pct"), signed=True),
                delta=f"{ui.fmt_num(res.get('uplift'), signed=True)} in total"
                if number(res.get("uplift")) is not None
                else None,
                delta_color="off",  # colour is kept for the verdict below
                delta_arrow="off",
                help="Actual minus predicted KPI over the test period, as a % of predicted, with "
                "the total underneath.",
            )
            b.metric(
                "p-value vs fake tests",
                p_value_text(res),
                help="Share of fake tests (no campaign) with an effect at least this extreme. "
                "Resolution is about 1 ÷ the number of fake tests.",
            )
            colour, icon, sentence = impact_verdict(res)
            st.markdown(f":{colour}[{icon} {sentence}]")
            actual = res.get("y_test_actual")
            predicted = res.get("y_pred_test")
            if actual is not None and predicted is not None:
                st.caption(
                    f"Actual {ui.fmt_num(sum(actual))} vs {ui.fmt_num(sum(predicted))} expected · "
                    f"{len(res.get('placebos') or [])} fake tests"
                )


# ---------------------------------------------------------------------------
# Charts and detail
# ---------------------------------------------------------------------------
def fit_section(
    runs: Sequence[MethodRun], metric: str, key: str, chart_key: str, indexed_key: str | None = None
) -> None:
    ok = [r for r in runs if r.ok]
    if not ok:
        return
    options = [r.key for r in ok]
    ui.ensure_choice(chart_key, options, options[0])
    with st.container(horizontal=True, vertical_alignment="bottom", gap="medium"):
        chosen = st.segmented_control(
            "Show model",
            options,
            format_func=METHOD_LABELS.get,
            key=chart_key,
            required=True,
            persist_state="page",
        )
        view = st.segmented_control(
            "Show as",
            ["Chart", "Table"],
            default="Chart",
            key=f"{key}_fit_view",
            required=True,
        )
        indexed = False
        if indexed_key:
            indexed = st.toggle(
                "Index to 100",
                key=indexed_key,
                persist_state="page",
                help="Show the series relative to the pre-period average (= 100).",
            )
    run = next(r for r in ok if r.key == chosen)
    frame = series_frame(run.result)
    if view == "Table":
        st.dataframe(
            frame,
            hide_index=True,
            width="stretch",
            height=380,
            column_config={
                "Date": st.column_config.DateColumn(format="D MMM YYYY"),
                **{
                    c: st.column_config.NumberColumn(format="localized")
                    for c in ("Actual", "Counterfactual", "Difference")
                },
            },
        )
        return frame
    st.plotly_chart(
        charts.fit_chart(frame, metric, indexed=indexed), theme=None, key=f"{key}_fit_{chosen}"
    )
    return frame


def detectability(runs: Sequence[MethodRun], frequency_label: str, window: int, key: str) -> None:
    curves, rows = {}, []
    for run in runs:
        if not run.ok:
            continue
        pcts = run.result.get("placebo_uplift_pcts")
        curve = compute_power_curve(pcts)
        if curve.empty:
            continue
        curves[run.key] = curve
        up, down = find_mde(curve, "power_lift"), find_mde(curve, "power_drop")
        rows.append(
            {
                "Model": run.label,
                "Fake tests": n_valid(pcts),
                "Smallest detectable uplift": f"+{up:.1f}%" if up is not None else "> +30%",
                "Smallest detectable decline": f"−{down:.1f}%" if down is not None else "< −30%",
            }
        )
    if not rows:
        st.info(
            "At least 5 fake tests are needed to estimate this — use a longer historical "
            "period or a shorter test length."
        )
        return
    st.markdown(
        f"How big would a real effect need to be for a **{window}-{frequency_label}** test to "
        "reliably show it? Each fake test gets a pretend effect added, and we count how often "
        "the design would flag it."
    )
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    direction = st.segmented_control(
        "Effect direction",
        ["power_lift", "power_drop"],
        format_func={"power_lift": "Uplift (campaign on)", "power_drop": "Decline (media off)"}.get,
        default="power_lift",
        key=f"{key}_power_dir",
        required=True,
    )
    st.plotly_chart(
        charts.power_chart(curves, METHOD_LABELS, direction, POWER_TARGET),
        theme=None,
        key=f"{key}_power_chart",
    )
    st.caption(
        "A planning guide, not a guarantee: it assumes the future is as noisy as the past, and "
        "precision is limited by the number of fake tests. One-sided test at 5%."
    )


def detail_expanders(
    runs: Sequence[MethodRun], frequency: str, include_impact: bool, key: str
) -> None:
    ok = [r for r in runs if r.ok]
    if not ok:
        return
    with st.expander("All diagnostics, side by side", icon=":material/table_chart:"):
        table = comparison_table(runs, include_impact)
        st.dataframe(table, hide_index=True, width="stretch")
    with st.expander("Rolling validation folds", icon=":material/stacked_line_chart:"):
        for run in ok:
            st.markdown(f"**{run.label}**")
            folds = folds_table(run.result, frequency)
            if folds.empty:
                st.caption("No folds — the historical period is too short for these settings.")
            else:
                st.dataframe(
                    folds,
                    hide_index=True,
                    width="stretch",
                    column_config={
                        c: st.column_config.NumberColumn(format="%.1f")
                        for c in ("sMAPE %", "Bias %", "Uplift error %")
                    },
                )
    with st.expander("Which controls the models used", icon=":material/hub:"):
        for run in ok:
            res = run.result
            st.markdown(f"**{run.label}** — {res['n_selected']} of {res['n_candidates']} used")
            selected = res.get("selected_df")
            if selected is not None and not selected.empty:
                shown = selected[selected["Non-zero Coefficient"]].drop(
                    columns=["Non-zero Coefficient"]
                )
                st.dataframe(shown, hide_index=True, width="stretch")


def download_results(
    runs: Sequence[MethodRun], include_impact: bool, file_name: str, key: str
) -> None:
    sheets: dict[str, pd.DataFrame | None] = {"Summary": comparison_table(runs, include_impact)}
    for run in runs:
        if run.ok:
            sheets[run.label[:28]] = series_frame(run.result)
    st.download_button(
        "Download results (.xlsx)",
        data=xlsx_bytes(sheets),
        file_name=file_name,
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        on_click="ignore",
        icon=":material/download:",
        key=f"{key}_download",
    )


VALIDATION_GUIDE = """
**What this step answers:** can your control regions predict the test regions' KPI well enough
that, once the campaign runs, the gap between actual and predicted is the campaign effect?

1. **Confidence badge** — the overall verdict. *High*: go ahead. *Moderate*: usable, but check
   the issues listed. *Low*: improve the controls or history before launching.
2. **Prediction error** — the main check: how far off the model is on history it hasn't seen
   (≤ 10% good, 10–15% moderate, > 15% high).
3. **Bias** — whether it consistently over- or under-predicts (within ±5% is good).
4. **Noise band** — how much "uplift" appears in fake tests where nothing happened. Your
   real effect needs to be clearly bigger than this.
5. **Detectable uplift** — the smallest real effect this design catches 80% of the time. If
   you expect less than this, lengthen the test, add test regions, or improve the controls.

*Your control group* and *data-optimised controls* are two independent ways to build the
prediction. When both agree, you can be more confident.
"""

IMPACT_GUIDE = """
**What this step answers:** how much did the KPI in the test regions change compared with what
the controls predict would have happened without the campaign?

1. **Measured uplift** — actual minus predicted over the test period, and as a % of predicted.
2. **p-value vs fake tests** — how often an effect this big appears in historical windows with
   no campaign. Below 0.05 is the usual bar. With few fake tests the p-value is coarse.
3. **Confidence badge** — how trustworthy the prediction itself is (from the same checks as the
   Validate step). A big uplift from a low-confidence model is not reliable.
4. **Chart** — the shaded area is the test period; the gap between the lines is the effect.

When *your control group* and *data-optimised controls* give similar uplifts, the result is
more robust. For an uncertainty range and a probability of a positive effect, run step 4.
"""

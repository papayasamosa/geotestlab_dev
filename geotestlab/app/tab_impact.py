"""Step 3 — Measure impact: actual vs predicted over a completed test."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from geotestlab.app import analysis_ui as aui
from geotestlab.app import charts, ui
from geotestlab.app.analysis_flow import RunSettings, observed_periods, run_methods
from geotestlab.app.sidebar import AppContext
from geotestlab.app.state import K, flash

TRAINING_FLOOR = {"weekly": 6, "daily": 14}
MAX_EXCLUDED_TEST_SHARE = 0.20


def _defaults(dates):
    n = len(dates)
    pre_end = max(1, int(n * 0.75) - 1)
    test_start = min(pre_end + 1, n - 1)
    test_end = min(test_start + 5, n - 1)
    return (dates[0], dates[pre_end]), (dates[test_start], dates[test_end])


def render(ctx: AppContext) -> None:
    ui.page_header(
        "Measure the impact of a completed test",
        "Compares what actually happened in the test regions with what your controls predict "
        "would have happened without the campaign.",
        step="Step 3 of 4",
    )
    frame = aui.prerequisites(ctx, "impact")
    if frame is None or not aui.coverage_ok(ctx, frame):
        return
    aui.context_line(ctx, frame)
    cfg = ctx.freq_config
    unit = cfg.period_label_plural
    dates = [ui.as_date(d) for d in frame.dates]
    if len(dates) < 10:
        st.error("At least 10 dates of KPI data are needed to measure impact.")
        return
    default_pre, default_test = _defaults(dates)

    problems = []
    with ui.card("impact_settings", "Test periods"):
        ui.ensure_range(K.I_PRE, dates, default_pre)
        pre = st.select_slider(
            "Pre-test period — history the model learns from",
            options=dates,
            key=K.I_PRE,
            value=st.session_state[K.I_PRE],
            format_func=ui.fmt_date,
            persist_state="page",
        )
        ui.ensure_range(K.I_TEST, dates, default_test)
        test = st.select_slider(
            "Test period — when the campaign ran",
            options=dates,
            key=K.I_TEST,
            value=st.session_state[K.I_TEST],
            format_func=ui.fmt_date,
            persist_state="page",
        )
        use_post = st.toggle(
            "Also show a post-test period",
            key=K.I_USE_POST,
            persist_state="page",
            help="Shown on the chart to check for carry-over; not used in the uplift.",
        )
        post = None
        if use_post:
            after = [d for d in dates if d > test[1]] or [dates[-1]]
            ui.ensure_range(K.I_POST, dates, (after[0], dates[-1]))
            post = st.select_slider(
                "Post-test period",
                options=dates,
                key=K.I_POST,
                value=st.session_state[K.I_POST],
                format_func=ui.fmt_date,
                persist_state="page",
            )
        if pre[1] >= test[0]:
            problems.append("The pre-test period must end before the test period starts.")
        if post is not None and post[0] <= test[1]:
            problems.append("The post-test period must start after the test period ends.")
        n_pre = observed_periods(frame.dates, pre[0], pre[1])
        n_test = observed_periods(frame.dates, test[0], test[1])
        c1, c2 = st.columns(2)
        floor = TRAINING_FLOOR[ctx.frequency]
        max_train = max(floor, n_pre - n_test)
        ui.ensure_int(
            K.I_MIN_TRAIN, floor, max_train, min(cfg.default_min_training_periods, max_train)
        )
        if max_train > floor:
            min_train = c1.slider(
                f"History needed before each fake test ({unit})",
                floor,
                max_train,
                key=K.I_MIN_TRAIN,
                persist_state="page",
            )
        else:
            min_train = floor
            c1.metric(f"History before each fake test ({unit})", floor)
        c2.metric(
            f"Test length ({unit})",
            n_test,
            help="Fake tests use the same length as your test so they're comparable.",
        )
        lag = st.toggle(
            f"Include {cfg.lag_label} lagged controls", key=K.I_LAG, persist_state="page"
        )

        all_test_dates = [d for d in ctx.kpi.dates(ctx.metric) if test[0] <= d <= test[1]]
        excluded_in_test = [d for d in all_test_dates if d in set(ctx.excluded)]
        share_excluded = len(excluded_in_test) / len(all_test_dates) if all_test_dates else 0.0
        override = True
        if share_excluded > MAX_EXCLUDED_TEST_SHARE:
            st.warning(
                f"{len(excluded_in_test)} of {len(all_test_dates)} test {unit} are excluded as "
                "data problems, so the uplift would cover only part of the test."
            )
            override = st.checkbox("Measure anyway", key="i_excluded_override")

    if n_test < 1:
        problems.append("The test period has no data.")
    if n_pre < min_train + max(n_test, 1):
        problems.append(
            f"Not enough pre-test history: {n_pre} {unit}; at least {min_train + n_test} needed "
            "for one fake test. Extend the pre-test period or reduce the history needed."
        )
    for problem in problems:
        st.warning(problem)
    if ctx.freq_blocked:
        st.warning("Confirm the data frequency in the sidebar before running.")
    blocked = bool(problems) or ctx.freq_blocked or not override
    sig = aui.signature(
        ctx,
        pre=tuple(d.isoformat() for d in pre),
        test=tuple(d.isoformat() for d in test),
        post=tuple(d.isoformat() for d in post) if post else None,
        min_train=min_train,
        lag=lag,
    )
    if st.button(
        "Measure impact",
        type="primary",
        disabled=blocked,
        icon=":material/play_arrow:",
        key="impact_run",
    ):
        settings = RunSettings(
            frequency=ctx.frequency,
            pre_start=pd.Timestamp(pre[0]),
            pre_end=pd.Timestamp(pre[1]),
            test_start=pd.Timestamp(test[0]),
            test_end=pd.Timestamp(test[1]),
            use_post=post is not None,
            post_start=pd.Timestamp(post[0]) if post else None,
            post_end=pd.Timestamp(post[1]) if post else None,
            window_periods=n_test,
            min_training_periods=min_train,
            lagged_controls=lag,
        )
        with st.spinner("Fitting the models and running fake tests…"):
            runs = run_methods(
                frame.agg_df,
                ctx.match["test_regions"],
                ctx.match["control_regions"],
                ctx.match.get("excluded_controls") or [],
                settings,
            )
        st.session_state[K.IMPACT] = {
            "runs": runs,
            "sig": sig,
            "settings": settings,
            "agg_df": frame.agg_df,
            "metric": ctx.metric,
            "frequency": ctx.frequency,
        }
        st.session_state.pop(K.BAYES, None)
        st.session_state.pop(K.BAYES_TRACE, None)
        if any(r.ok for r in runs):
            flash(st.session_state, "success", "Impact measured.")
        st.rerun()

    stored = st.session_state.get(K.IMPACT)
    if not stored:
        return
    st.markdown("### Results")
    if stored["sig"] != sig:
        st.info(
            "You've changed the settings since this run — measure again to update.",
            icon=":material/update:",
        )
    runs = stored["runs"]
    aui.run_messages(runs)
    if not any(r.ok for r in runs):
        return
    aui.impact_cards(runs)
    with ui.card(
        "impact_fit",
        "Actual against predicted",
        "The gap between the lines in the shaded test period is the measured effect.",
    ):
        aui.fit_section(runs, stored["metric"], "impact", K.I_CHART, K.I_INDEXED)
    chosen = next((r for r in runs if r.ok and r.key == st.session_state.get(K.I_CHART)), None)
    chosen = chosen or next(r for r in runs if r.ok)
    placebo_card = ui.card(
        "impact_placebo",
        "Is it bigger than normal variation?",
        "Each bar counts fake tests: windows before the campaign, measured the same way. "
        "An uplift far outside the bars is unlikely to be chance.",
    )
    placebo_card.plotly_chart(
        charts.placebo_chart(
            list(
                chosen.result.get("placebo_uplift_pcts")
                if chosen.result.get("placebo_uplift_pcts") is not None
                else []
            ),
            chosen.result.get("uplift_pct"),
        ),
        theme=None,
        key=f"impact_placebo_{chosen.key}",
    )
    aui.detail_expanders(runs, stored["frequency"], include_impact=True, key="impact")
    with st.expander("How to read these results", icon=":material/school:"):
        st.markdown(aui.IMPACT_GUIDE)
    with st.container(horizontal=True, gap="small"):
        aui.download_results(runs, True, "geotest_impact.xlsx", "impact")
        ui.next_button("Next: Bayesian TBR (uncertainty range)", ui.TAB_BAYES, "impact_next")

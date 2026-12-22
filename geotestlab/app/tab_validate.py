"""Step 2 — Validate: can the controls predict the test regions on history?"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from geotestlab.app import analysis_ui as aui
from geotestlab.app import ui
from geotestlab.app.analysis_flow import RunSettings, observed_periods, run_methods
from geotestlab.app.sidebar import AppContext
from geotestlab.app.state import K, flash

WINDOW_BOUNDS = {"weekly": (2, 12), "daily": (7, 90)}
TRAINING_FLOOR = {"weekly": 6, "daily": 14}


def render(ctx: AppContext) -> None:
    ui.page_header(
        "Validate the design before launch",
        "Checks, on history, whether your control regions predict the test regions well — and "
        "how big an effect a test of your planned length could detect.",
    )
    frame = aui.prerequisites(ctx, "validate")
    if frame is None or not aui.coverage_ok(ctx, frame):
        return
    aui.context_line(ctx, frame)
    cfg = ctx.freq_config
    unit = cfg.period_label_plural
    dates = [ui.as_date(d) for d in frame.dates]
    if len(dates) < 10:
        st.error("At least 10 dates of KPI history are needed to validate a design.")
        return

    with st.container(border=True):
        st.markdown("**Settings**")
        ui.ensure_range(K.V_HISTORY, dates, (dates[0], dates[-1]))
        history = st.select_slider(
            "Historical period to check against",
            options=dates,
            key=K.V_HISTORY,
            value=st.session_state[K.V_HISTORY],
            format_func=ui.fmt_date,
            persist_state="page",
            help="Use stable history before the planned test. Leave out periods with unusual "
            "activity in the test or control regions.",
        )
        n_hist = observed_periods(frame.dates, history[0], history[1])
        lo_w, hi_w = WINDOW_BOUNDS[ctx.frequency]
        c1, c2 = st.columns(2)
        ui.ensure_int(K.V_WINDOW, lo_w, hi_w, cfg.default_validation_horizon_periods)
        window = c1.slider(
            f"Planned test length ({unit})",
            lo_w,
            hi_w,
            key=K.V_WINDOW,
            persist_state="page",
            help="Fake tests of this length are run across history. Match your planned campaign.",
        )
        floor = TRAINING_FLOOR[ctx.frequency]
        max_train = max(floor, n_hist - window)
        ui.ensure_int(
            K.V_MIN_TRAIN, floor, max_train, min(cfg.default_min_training_periods, max_train)
        )
        if max_train > floor:
            min_train = c2.slider(
                f"History needed before each fake test ({unit})",
                floor,
                max_train,
                key=K.V_MIN_TRAIN,
                persist_state="page",
                help="More history makes each model more realistic but leaves fewer fake tests.",
            )
        else:
            min_train = floor
            c2.metric(f"History before each fake test ({unit})", floor)
        lag = st.toggle(
            f"Include {cfg.lag_label} lagged controls",
            key=K.V_LAG,
            persist_state="page",
            help="Adds each control's KPI from one period earlier as an extra predictor. Can help "
            "when the test regions react with a delay; judge it by the prediction error.",
        )
        windows = max(0, n_hist - min_train - window + 1)
        st.caption(f"{n_hist} {unit} of history · about {windows} fake tests")

    enough = n_hist >= min_train + window
    if not enough:
        st.warning(
            f"Not enough history: {n_hist} {unit} is less than {min_train} + {window}. Lengthen "
            "the historical period, shorten the test, or reduce the history needed."
        )
    if ctx.freq_blocked:
        st.warning("Confirm the data frequency in the sidebar before running.")
    sig = aui.signature(
        ctx,
        history=tuple(d.isoformat() for d in history),
        window=window,
        min_train=min_train,
        lag=lag,
    )
    if st.button(
        "Run validation",
        type="primary",
        disabled=not enough or ctx.freq_blocked,
        icon=":material/play_arrow:",
        key="validate_run",
    ):
        settings = RunSettings(
            frequency=ctx.frequency,
            pre_start=pd.Timestamp(history[0]),
            pre_end=pd.Timestamp(history[1]),
            test_start=None,
            test_end=None,
            use_post=False,
            post_start=None,
            post_end=None,
            window_periods=window,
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
        st.session_state[K.VALIDATION] = {
            "runs": runs,
            "sig": sig,
            "window": window,
            "metric": ctx.metric,
            "frequency": ctx.frequency,
        }
        if any(r.ok for r in runs):
            flash(st.session_state, "success", "Validation complete.")
        st.rerun()

    stored = st.session_state.get(K.VALIDATION)
    if not stored:
        return
    st.divider()
    st.markdown("### Results")
    if stored["sig"] != sig:
        st.info(
            "You've changed the settings since this run — run validation again to update.",
            icon=":material/update:",
        )
    runs = stored["runs"]
    aui.run_messages(runs)
    if not any(r.ok for r in runs):
        return
    aui.validation_cards(runs)
    st.markdown("#### How well the controls track the test regions")
    st.caption("Fitted on the historical period. The closer the lines, the better the prediction.")
    aui.fit_section(runs, stored["metric"], "validate", K.V_CHART)
    with st.expander(
        "What size of effect could this design detect?", expanded=True, icon=":material/target:"
    ):
        aui.detectability(runs, ctx.freq_config.period_label_singular, stored["window"], "validate")
    aui.detail_expanders(runs, stored["frequency"], include_impact=False, key="validate")
    with st.expander("How to read these results", icon=":material/school:"):
        st.markdown(aui.VALIDATION_GUIDE)
    c1, c2 = st.columns([1, 3])
    with c1:
        aui.download_results(runs, False, "geotest_validation.xlsx", "validate")
    with c2:
        ui.next_button("Next: measure impact (after the test)", ui.TAB_IMPACT, "validate_next")

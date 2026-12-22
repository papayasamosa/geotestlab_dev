"""Step 4 — Bayesian time-based regression on the measured test."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from geotestlab.app import charts, ui
from geotestlab.app.analysis_flow import METHOD_LABELS, xlsx_bytes
from geotestlab.app.sidebar import AppContext
from geotestlab.app.state import SAMPLING_PROFILES, K, flash
from geotestlab.bayesian import BayesianConfig, run_bayesian
from geotestlab.bayesian.ui import render_mcmc_diagnostics
from geotestlab.matching import POPULATION_COL
from geotestlab.validation import dates_are_contiguous

ESS_MIN = 500

GUIDE = """
**What this adds to step 3:** a full probability range for the uplift, built from a Bayesian
version of the same actual-vs-predicted model.

- **Estimated uplift** — the model's best estimate of the extra KPI caused by the campaign.
- **Chance of a positive effect** — e.g. 97% means the data strongly favour a real uplift.
  Above 95% is strong evidence; 80–95% suggestive; below that, inconclusive.
- **94% range** — where the true uplift most plausibly lies, including normal week-to-week
  noise. Entirely above zero = strong evidence of an uplift.
- **Sampling checks** — the four diagnostics should all pass. If any warns, re-run with the
  Standard profile before relying on the numbers.
- **Noise streaks (AR(1))** — on by default. If high weeks tend to follow high weeks, the
  model widens the range to stay honest.
"""


def _controls_for(run, match) -> list[str]:
    if run.key == "matched":
        return [r for r in run.controls_offered]
    return list(run.result.get("selected_regions") or [])


def render(ctx: AppContext) -> None:
    ui.page_header(
        "Bayesian time-based regression",
        "A probabilistic read-out of the test measured in step 3: the likely size of the uplift, "
        "a 94% range, and the chance the effect is positive.",
        step="Step 4 of 4",
    )
    impact = st.session_state.get(K.IMPACT)
    if not ctx.match_ok:
        ui.need(
            "First choose your groups (step 1) and measure the test (step 3).",
            ui.TAB_DESIGN,
            key="bayes_need_design",
        )
        return
    if not impact or not any(r.ok for r in impact["runs"]):
        ui.need(
            "Measure the test in step 3 first — this step reuses its periods and data.",
            ui.TAB_IMPACT,
            key="bayes_need_impact",
        )
        return
    settings = impact["settings"]
    ok_runs = [r for r in impact["runs"] if r.ok]
    st.caption(
        f"**{impact['metric']}** · test {ui.fmt_range(settings.test_start, settings.test_end)} · "
        f"pre-test {ui.fmt_range(settings.pre_start, settings.pre_end)}"
    )

    with ui.card("bayes_settings", "Settings"):
        options = [r.key for r in ok_runs]
        ui.ensure_choice(K.B_METHOD, options, "matched")
        method = st.segmented_control(
            "Controls to use",
            options,
            format_func=METHOD_LABELS.get,
            key=K.B_METHOD,
            required=True,
            persist_state="page",
            help="Your control group, or the controls a data-optimised model selected in step 3.",
        )
        run = next(r for r in ok_runs if r.key == method)
        controls = _controls_for(run, ctx.match)
        st.caption(
            f"{len(controls)} control regions: "
            + ", ".join(controls[:15])
            + ("…" if len(controls) > 15 else "")
        )
        c1, c2 = st.columns(2)
        pre_dates = sorted(
            d
            for d in pd.to_datetime(impact["agg_df"]["date"].unique())
            if settings.pre_start <= d <= settings.pre_end
        )
        gaps = [
            d for d in ctx.excluded if settings.pre_start <= pd.Timestamp(d) <= settings.pre_end
        ]
        has_gap = not dates_are_contiguous(pre_dates, ctx.freq_config)
        if K.B_AR1 not in st.session_state:
            st.session_state[K.B_AR1] = not has_gap
        ar1 = c1.toggle(
            "Allow for noise streaks (AR(1), recommended)",
            key=K.B_AR1,
            persist_state="page",
            help="If a high week tends to follow a high week, totals are less certain; the model "
            "measures this and widens the range. Needs a pre-test period without gaps.",
        )
        structural_ok = ctx.basis == "demographics"
        priors = c2.toggle(
            "Structurally informed priors",
            key=K.B_PRIORS,
            persist_state="page",
            disabled=not structural_ok,
            help="Gives demographically closer controls more freedom in the model. Demographic "
            "matching only."
            if structural_ok
            else "Only available with demographic matching.",
        )
        ui.ensure_choice(K.B_PROFILE, list(SAMPLING_PROFILES), "standard")
        profile = st.segmented_control(
            "Sampling",
            list(SAMPLING_PROFILES),
            format_func=lambda k: SAMPLING_PROFILES[k]["label"],
            key=K.B_PROFILE,
            required=True,
            persist_state="page",
            help="Standard is the reference profile for final read-outs. Quick check takes "
            "roughly a third of the time.",
        )
    if not controls:
        st.warning(
            "This model kept no controls, so Bayesian TBR can't run with it. Choose another."
        )
    ar1_blocked = bool(ar1 and has_gap)
    if ar1_blocked:
        example = f" (e.g. {ui.fmt_date(gaps[0], True)})" if gaps else ""
        st.warning(
            "Noise streaks (AR(1)) need an unbroken pre-test period, but it has a gap — "
            f"{ui.plural(len(gaps), 'excluded date') if gaps else 'missing dates'}{example}. "
            "Turn AR(1) off, or in step 3 start the pre-test period after the gap and measure again."
        )
    elif has_gap:
        st.caption("AR(1) is off because the pre-test period has a gap (excluded dates).")

    # Everything on this tab that changes the posterior; the impact run's own
    # settings are covered because a new impact run clears these results.
    sig = {
        "method": run.key,
        "controls": tuple(controls),
        "ar1": bool(ar1),
        "priors": bool(priors and structural_ok),
        "profile": profile,
    }
    if st.button(
        "Run Bayesian TBR",
        type="primary",
        disabled=not controls or ar1_blocked,
        icon=":material/play_arrow:",
        key="bayes_run",
    ):
        prof = SAMPLING_PROFILES[profile]
        config = BayesianConfig(
            method_name=run.key,
            control_list=tuple(controls),
            test_regions=tuple(ctx.match["test_regions"]),
            geo_col=ctx.universe.geo_col,
            feature_cols=tuple(ctx.universe.features),
            weight_dict=ctx.match.get("weights") or None,
            population_col=POPULATION_COL,
            time_series_frequency=impact["frequency"],
            include_lagged_controls=bool(settings.lagged_controls),
            lag_periods=ctx.freq_config.lag_periods,
            use_structural_priors=bool(priors and structural_ok),
            use_ar1_errors=bool(ar1),
            pre_start=settings.pre_start,
            pre_end=settings.pre_end,
            test_start=settings.test_start,
            test_end=settings.test_end,
            use_post=settings.use_post,
            post_start=settings.post_start,
            post_end=settings.post_end,
            mcmc_draws=prof["draws"],
            mcmc_tune=prof["tune"],
            mcmc_chains=prof["chains"],
        )
        with st.spinner("Sampling the model — usually 1–5 minutes…"):
            result = run_bayesian(
                model_agg_df=impact["agg_df"],
                structural_agg_df=ctx.universe.agg_df,
                config=config,
                selected_metric=impact["metric"],
            )
        for message in result.blockers + result.errors:
            st.error(message)
        if result.completed:
            out = result.to_dict()
            out["method"] = run.key
            out["warnings"] = list(result.warnings)
            out["profile"] = profile
            out["sig"] = sig
            st.session_state[K.BAYES] = out
            st.session_state[K.BAYES_TRACE] = result.trace
            flash(st.session_state, "success", "Bayesian TBR complete.")
            st.rerun()

    bayes = st.session_state.get(K.BAYES)
    if not bayes:
        return
    st.markdown(f"### Results: {METHOD_LABELS.get(bayes.get('method'), '').lower()}")
    if bayes.get("sig") != sig:
        st.info(
            "You've changed the settings since this run — these results are from the previous "
            "settings. Run Bayesian TBR again to update.",
            icon=":material/update:",
        )
    for warning in bayes.get("warnings") or []:
        st.warning(warning)
    pct = bayes.get("uplift_pct")
    has_pct = pct is not None and np.isfinite(pct)
    total = ui.fmt_num(bayes["mean_uplift"], signed=True)
    row = ui.kpi_row("bayes")
    row.metric(
        "Estimated uplift",
        ui.fmt_pct(pct, signed=True) if has_pct else total,
        delta=f"{total} in total" if has_pct else None,
        delta_color="off",
        delta_arrow="off",
        height="stretch",
        border=True,
        help="Posterior mean of actual minus counterfactual over the test period.",
    )
    row.metric(
        "Chance the effect is positive",
        f"{bayes['prob_pos']:.0%}",
        border=True,
        height="stretch",
        help="Posterior probability that the uplift is above zero.",
    )
    low, high = bayes["uplift_pi_lower"], bayes["uplift_pi_upper"]
    total_range = f"{ui.fmt_num(low, signed=True)} to {ui.fmt_num(high, signed=True)}"
    # Same denominator as the headline uplift_pct: the mean predictive total
    # (uplift = actual - predictive total per draw), not the fitted-mean sum,
    # which differs when AR(1) carries a residual into the test period.
    expected = float(np.sum(bayes["y_test_actual"])) - float(bayes["mean_uplift"])
    range_pct = has_pct and expected > 0
    row.metric(
        "94% range",
        f"{ui.fmt_pct(100 * low / expected, signed=True)} to "
        f"{ui.fmt_pct(100 * high / expected, signed=True)}"
        if range_pct
        else total_range,
        delta=f"{total_range} in total" if range_pct else None,
        delta_color="off",
        delta_arrow="off",
        border=True,
        height="stretch",
        help="94% predictive interval for the total uplift, including normal noise.",
    )
    p = bayes["prob_pos"]
    if p >= 0.95 or p <= 0.05:
        colour = "green" if p >= 0.95 else "red"
        st.markdown(
            f":{colour}[:material/check_circle: Strong evidence of a "
            f"{'positive' if p >= 0.95 else 'negative'} effect.]"
        )
    elif p >= 0.80 or p <= 0.20:
        st.markdown(
            f":orange[:material/warning: Directionally {'up' if p >= 0.80 else 'down'}, "
            "but not conclusive.]"
        )
    elif bayes["mean_uplift"] > 0:
        st.markdown(
            ":gray[:material/remove: Directionally up, but not significant: "
            "the effect could plausibly be zero.]"
        )
    else:
        st.markdown(":gray[:material/remove: Inconclusive — the effect could plausibly be zero.]")
    st.caption(
        f"Model fit on the pre-test period: correlation {bayes['corr']:.3f} · R² {bayes['r2']:.3f} "
        f"· error {bayes['smape']:.1f}%"
    )

    fit_card = ui.card(
        "bayes_fit",
        "Actual against counterfactual",
        "The dashed line is what the model expects with no campaign.",
    )
    fit_card.plotly_chart(
        charts.bayes_fit_chart(bayes, bayes["selected_metric"]), theme=None, key="bayes_fit_chart"
    )
    fit_card.caption(
        "Shaded grey: the plausible range of the KPI had there been no campaign. Actuals well "
        "above the band in the test period point to a real uplift."
        + (
            f" Noise streakiness ρ ≈ {bayes['rho_mean']:.2f} was allowed for."
            if bayes.get("use_ar1_errors") and bayes.get("rho_mean") is not None
            else ""
        )
    )
    draws_card = ui.card(
        "bayes_draws",
        "How sure is the uplift?",
        "Each bar counts the model's estimates of the total uplift. The further the bars sit "
        "from zero, the stronger the evidence.",
    )
    draws_card.plotly_chart(
        charts.posterior_chart(
            bayes["uplift_samples"],
            bayes["mean_uplift"],
            bayes["uplift_pi_lower"],
            bayes["uplift_pi_upper"],
        ),
        theme=None,
        key="bayes_posterior_chart",
    )
    trace = st.session_state.get(K.BAYES_TRACE)
    if trace is not None:
        render_mcmc_diagnostics(bayes, trace, ess_min_threshold=ESS_MIN, plain=True)
    with st.expander("Coefficient priors and posteriors", icon=":material/functions:"):
        st.caption(f"Prior style: {bayes['prior_style']}")
        st.dataframe(bayes["structural_prior_df"], hide_index=True, width="stretch")
    with st.expander("How to read these results", icon=":material/school:"):
        st.markdown(GUIDE)

    series = pd.DataFrame(
        {
            "Date": list(bayes["pre_dates"]) + list(bayes["test_dates"]),
            "Actual": list(bayes["y_pre"]) + list(bayes["y_test_actual"]),
            "Counterfactual (mean)": list(bayes["y_pred_pre_mean"])
            + list(bayes["y_pred_test_mean"]),
            "Lower 94%": list(bayes["pre_lower_mean_hdi"]) + list(bayes["test_lower_pi"]),
            "Upper 94%": list(bayes["pre_upper_mean_hdi"]) + list(bayes["test_upper_pi"]),
        }
    )
    summary = pd.DataFrame(
        {
            "Measure": [
                "Estimated uplift",
                "Uplift %",
                "P(uplift > 0)",
                "94% lower",
                "94% upper",
                "Controls",
                "Sampling",
            ],
            "Value": [
                bayes["mean_uplift"],
                pct,
                bayes["prob_pos"],
                bayes["uplift_pi_lower"],
                bayes["uplift_pi_upper"],
                ", ".join(bayes.get("control_list") or []),
                SAMPLING_PROFILES.get(bayes.get("profile"), {}).get("label", ""),
            ],
        }
    )
    st.download_button(
        "Download results (.xlsx)",
        data=xlsx_bytes(
            {
                "Summary": summary,
                "Series": series,
                "Uplift draws": pd.DataFrame({"Uplift": bayes["uplift_samples"]}),
            }
        ),
        file_name="geotest_bayesian_tbr.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        on_click="ignore",
        icon=":material/download:",
        key="bayes_download",
    )

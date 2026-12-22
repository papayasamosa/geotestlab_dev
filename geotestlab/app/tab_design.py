"""Step 1 — Design: choose test regions and build a balanced control group."""

from __future__ import annotations

from datetime import UTC, datetime

import pandas as pd
import streamlit as st

from geotestlab.app import charts, loaders, ui
from geotestlab.app.design_file import design_filename, design_to_json
from geotestlab.app.matching_flow import (
    MAX_CONTROL_POOL,
    SETUP_LABELS,
    SMD_GOOD,
    SMD_HIGH,
    STRATEGY_HELP,
    STRATEGY_LABELS,
    MatchingError,
    assignments_table,
    assignments_xlsx,
    balance_rating,
    default_pool_range,
    feature_label,
    manual_groups,
    run_auto_match,
    run_rules_match,
)
from geotestlab.app.sidebar import AppContext
from geotestlab.app.state import K, clear_results, collect_design, flash
from geotestlab.matching import MatchConstraints

VIEWS = ["Groups", "Balance", "Search details"]


def _region_picker(label, key, options, fmt, help=None, placeholder="Choose regions"):
    ui.ensure_multi(key, options)
    return st.multiselect(
        label,
        options,
        key=key,
        format_func=fmt,
        help=help,
        placeholder=placeholder,
        persist_state="page",
    )


def _search_settings(ctx: AppContext, setup: str, pool_size: int) -> dict:
    """Strategy, control-group size and feature weights (not used for 'pick both')."""
    universe = ctx.universe
    settings = {"strategy": "basic", "one_to_one": False, "size_range": None, "iterations": 1000}
    if setup == "pick_both":
        return settings
    with st.expander("Search settings", icon=":material/tune:"):
        ui.ensure_choice(K.STRATEGY, list(STRATEGY_LABELS), "basic")
        c1, c2 = st.columns([3, 2])
        with c1:
            settings["strategy"] = st.segmented_control(
                "Search effort",
                list(STRATEGY_LABELS),
                format_func=STRATEGY_LABELS.get,
                key=K.STRATEGY,
                required=True,
                persist_state="page",
                help="\n\n".join(
                    f"**{STRATEGY_LABELS[k]}** — {v}" for k, v in STRATEGY_HELP.items()
                ),
            )
        with c2:
            settings["one_to_one"] = st.toggle(
                "One control per test region",
                key=K.ONE_TO_ONE,
                persist_state="page",
                help="Use exactly as many controls as test regions.",
            )
        upper = min(pool_size, MAX_CONTROL_POOL)
        if not settings["one_to_one"] and upper >= 2:
            ui.ensure_int_range(K.POOL_RANGE, 2, upper, default_pool_range(pool_size))
            if upper > 2:
                settings["size_range"] = st.slider(
                    "Control group size to consider",
                    min_value=2,
                    max_value=upper,
                    key=K.POOL_RANGE,
                    value=st.session_state[K.POOL_RANGE],
                    persist_state="page",
                    help="Every size in this range is tried; the best-balanced one is kept.",
                )
            else:
                settings["size_range"] = (2, 2)
        if settings["strategy"] == "advanced":
            ui.ensure_int(K.GENETIC_ITERS, 100, 5000, 1000)
            settings["iterations"] = st.slider(
                "Search iterations per size",
                100,
                5000,
                step=100,
                key=K.GENETIC_ITERS,
                persist_state="page",
            )
        if setup == "rules":
            ui.ensure_int(K.RULE_ITERS, 500, 10000, 2000)
            st.slider(
                "Test-group search intensity",
                500,
                10000,
                step=500,
                key=K.RULE_ITERS,
                persist_state="page",
                help="How many candidate test groups are tried when building from rules.",
            )
        if universe.basis == "demographics":
            st.markdown("**Feature importance**")
            st.caption("Raise a weight to prioritise balance on that feature; 0 ignores it.")
            weights = st.session_state.setdefault(K.WEIGHTS, {})
            editor_df = pd.DataFrame(
                {
                    "Feature": universe.features,
                    "Weight": [float(weights.get(f, 1.0)) for f in universe.features],
                }
            )
            edited = st.data_editor(
                editor_df,
                key=f"m_weights_editor_{st.session_state.get(K.WEIGHTS_NONCE, 0)}",
                hide_index=True,
                disabled=["Feature"],
                height=min(36 * len(editor_df) + 40, 420),
                column_config={
                    "Weight": st.column_config.NumberColumn(
                        min_value=0, max_value=10, step=1, format="%d"
                    )
                },
            )
            st.session_state[K.WEIGHTS] = {
                f: float(w) for f, w in zip(edited["Feature"], edited["Weight"].fillna(1.0))
            }
            st.button(
                "Reset all weights to 1",
                key="m_reset_weights",
                on_click=_reset_weights,
                type="tertiary",
                icon=":material/restart_alt:",
            )
    return settings


def _reset_weights() -> None:
    st.session_state[K.WEIGHTS] = {}
    st.session_state[K.WEIGHTS_NONCE] = int(st.session_state.get(K.WEIGHTS_NONCE, 0)) + 1


def _kpi_window(ctx: AppContext) -> None:
    dates = ctx.kpi.dates(ctx.metric)
    ui.ensure_range(K.KP_WINDOW, dates, (dates[0], dates[-1]))
    st.select_slider(
        "Match on this KPI history (pre-period)",
        options=dates,
        key=K.KP_WINDOW,
        value=st.session_state[K.KP_WINDOW],
        format_func=lambda d: ui.fmt_date(d),
        persist_state="page",
        on_change=lambda: clear_results(st.session_state),
        help="Regions are matched on the shape of their KPI over this window. Leave out any "
        "dates inside the planned test.",
    )


def _store(ctx: AppContext, setup: str, settings: dict, outcome, excluded_controls) -> None:
    st.session_state[K.MATCH] = {
        "basis": ctx.basis,
        "market": ctx.market,
        "geo_level": ctx.universe.geo_col,
        "kpi_window": (
            [d.isoformat() for d in st.session_state[K.KP_WINDOW]]
            if ctx.basis == "kpi_history"
            else None
        ),
        "setup_mode": setup,
        "strategy": settings["strategy"] if setup != "pick_both" else None,
        "test_regions": outcome.test_regions,
        "control_regions": outcome.control_regions,
        "control_pool": outcome.control_pool,
        "excluded_controls": sorted(set(excluded_controls)),
        "weights": {
            f: w for f, w in (st.session_state.get(K.WEIGHTS) or {}).items() if float(w) != 1.0
        }
        if ctx.basis == "demographics"
        else {},
        "size_curve": outcome.size_curve,
        "convergence": outcome.convergence,
        "achieved_share": outcome.achieved_share,
        "target_share": st.session_state.get(K.RULE_SHARE) if setup == "rules" else None,
        "messages": outcome.messages,
        "source": "run",
        "created_at": datetime.now(UTC).isoformat(),
    }
    clear_results(st.session_state)


def _run(ctx: AppContext, setup: str, settings: dict, picks: dict) -> None:
    universe = ctx.universe
    weights = (st.session_state.get(K.WEIGHTS) or {}) if universe.basis == "demographics" else {}
    bar = st.progress(0.0, text="Searching…")

    def progress(i, total, n):
        bar.progress(i / total, text=f"Tried {n} controls ({i} of {total} sizes)")

    try:
        if setup == "pick_both":
            outcome = manual_groups(picks["test"], picks["control"])
            excluded = []
        elif setup == "pick_test":
            pool = [
                r for r in universe.regions if r not in set(picks["test"]) | set(picks["exclude"])
            ]
            outcome = run_auto_match(
                universe,
                picks["test"],
                pool,
                weights,
                settings["strategy"],
                settings["size_range"],
                settings["one_to_one"],
                settings["iterations"],
                progress,
            )
            excluded = picks["exclude"]
        else:
            constraints = MatchConstraints(
                exclude_from_both=tuple(picks["excl_both"]),
                force_test_include=tuple(picks["force_test"]),
                test_only_exclude=tuple(picks["never_test"]),
                force_control_include=tuple(picks["force_ctrl"]),
                control_only_exclude=tuple(picks["never_ctrl"]),
            )
            outcome = run_rules_match(
                universe,
                constraints,
                picks["share"],
                picks["tolerance"],
                st.session_state.get(K.RULE_ITERS, 2000),
                weights,
                settings["strategy"],
                settings["size_range"],
                settings["one_to_one"],
                settings["iterations"],
                progress,
            )
            excluded = list(picks["never_ctrl"]) + list(picks["excl_both"])
    except MatchingError as exc:
        bar.empty()
        st.error(str(exc))
        return
    bar.empty()
    _store(ctx, setup, settings, outcome, excluded)
    flash(
        st.session_state,
        "success",
        f"Groups ready: {len(outcome.test_regions)} test and {len(outcome.control_regions)} "
        "control regions. Review the balance below, then save the design file.",
    )
    st.rerun()


def _inputs(ctx: AppContext) -> tuple[str, dict, dict]:
    universe = ctx.universe
    regions = universe.regions
    shares = universe.share_map()
    size = universe.size_label

    def fmt(region):
        return f"{region} · {shares.get(region, 0):.1f}%"

    ui.ensure_choice(K.SETUP, list(SETUP_LABELS), "pick_test")
    setup = st.segmented_control(
        "How do you want to build the groups?",
        list(SETUP_LABELS),
        format_func=SETUP_LABELS.get,
        key=K.SETUP,
        required=True,
        persist_state="page",
    )
    st.caption(f"Percentages show each region's share of total {size}.")
    picks: dict = {}
    left, right = st.columns(2)
    with left, st.container(border=True, height="stretch", key="card_test_group"):
        st.markdown("#### Test group")
        st.caption("Gets the campaign.")
        if setup in ("pick_test", "pick_both"):
            picks["test"] = _region_picker(
                "Test regions", K.TEST, regions, fmt, placeholder="Choose test regions"
            )
            if picks["test"]:
                st.caption(
                    f"{ui.plural(len(picks['test']), 'region')} · "
                    f"{universe.share(picks['test']):.1f}% of {size}"
                )
        else:
            ui.ensure_int(K.RULE_SHARE, 5, 80, 25)
            ui.ensure_int(K.RULE_TOL, 1, 30, 5)
            picks["share"] = st.slider(
                f"Target share of {size} (%)", 5, 80, key=K.RULE_SHARE, persist_state="page"
            )
            picks["tolerance"] = st.slider(
                "Tolerance (± percentage points)", 1, 30, key=K.RULE_TOL, persist_state="page"
            )
            picks["force_test"] = _region_picker(
                "Always in test (optional)", K.RULE_FORCE_TEST, regions, fmt, placeholder="None"
            )
            picks["never_test"] = _region_picker(
                "Never in test (optional)",
                K.RULE_NEVER_TEST,
                regions,
                fmt,
                placeholder="None",
                help="These can still be used as controls.",
            )
    with right, st.container(border=True, height="stretch", key="card_control_group"):
        st.markdown("#### Control group")
        st.caption("No campaign. Shows what would have happened without it.")
        if setup == "pick_test":
            options = [r for r in regions if r not in set(picks["test"])]
            picks["exclude"] = _region_picker(
                "Never use as controls (optional)",
                K.CTRL_EXCLUDE,
                options,
                fmt,
                placeholder="None",
                help="e.g. regions with other activity planned, or known data problems.",
            )
            pool = len(options) - len(picks["exclude"])
            st.caption(f"The app will pick the best controls from {pool} regions.")
        elif setup == "pick_both":
            options = [r for r in regions if r not in set(picks["test"])]
            picks["control"] = _region_picker(
                "Control regions", K.CTRL, options, fmt, placeholder="Choose control regions"
            )
            pool = len(picks["control"])
            if picks["control"]:
                st.caption(
                    f"{ui.plural(len(picks['control']), 'region')} · "
                    f"{universe.share(picks['control']):.1f}% of {size}"
                )
        else:
            picks["force_ctrl"] = _region_picker(
                "Always eligible as control (optional)",
                K.RULE_FORCE_CTRL,
                regions,
                fmt,
                placeholder="None",
                help="Can't be chosen for test; the search decides if it's used.",
            )
            picks["never_ctrl"] = _region_picker(
                "Never as control (optional)", K.RULE_NEVER_CTRL, regions, fmt, placeholder="None"
            )
            picks["excl_both"] = _region_picker(
                "Leave out entirely (optional)",
                K.RULE_EXCL_BOTH,
                regions,
                fmt,
                placeholder="None",
                help="Excluded from both groups. Still counts towards total market size.",
            )
            pool = len(
                set(regions)
                - set(picks["force_test"])
                - set(picks["excl_both"])
                - set(picks["never_ctrl"])
            )
            st.caption(
                "The test group is built to hit the target share; controls are then matched to it."
            )
    settings = _search_settings(ctx, setup, pool)
    return setup, settings, picks


def _proportion_features(universe) -> set[str]:
    out = set()
    for f in universe.features:
        values = pd.to_numeric(universe.agg_df[f], errors="coerce").dropna()
        if not values.empty and values.min() >= 0 and values.max() <= 1:
            out.add(f)
    return out


def _results(ctx: AppContext) -> None:
    match, universe = ctx.match, ctx.universe
    metrics = ctx.match_metrics()
    with st.container(horizontal=True, vertical_alignment="center", gap="small", key="groups_head"):
        st.markdown("### Your groups", width="content")
        ui.balance_badge(balance_rating(metrics.mean_abs_smd) if metrics else "unknown")
    if match.get("source") == "file":
        loaded = st.session_state.get(K.LOADED_DESIGN) or {}
        st.caption(
            f"Loaded from design file{' “' + loaded.get('name') + '”' if loaded.get('name') else ''}."
        )
    else:
        how = SETUP_LABELS.get(match["setup_mode"], "")
        effort = f" · {STRATEGY_LABELS[match['strategy']]} search" if match.get("strategy") else ""
        st.caption(f"{how}{effort}.")
    known = set(universe.regions)
    missing = [r for r in match["test_regions"] + match["control_regions"] if r not in known]
    if missing:
        st.warning(
            f"{len(missing)} region(s) in these groups aren't in the current data and are ignored: "
            + ", ".join(missing[:10])
            + ("…" if len(missing) > 10 else "")
        )
    for message in match.get("messages") or []:
        st.info(message)
    if metrics is None:
        st.error("Balance can't be calculated for these groups with the current data.")
        return

    size = universe.size_label
    row = ui.kpi_row("groups")
    row.metric("Test regions", len(match["test_regions"]), border=True, height="stretch")
    row.metric("Control regions", len(match["control_regions"]), border=True, height="stretch")
    row.metric(
        "Test share",
        ui.fmt_pct(metrics.test_share),
        border=True,
        height="stretch",
        help=f"Share of total {size} in the test regions.",
    )
    row.metric(
        "Control share",
        ui.fmt_pct(metrics.control_share),
        border=True,
        height="stretch",
        help=f"Share of total {size} in the control regions.",
    )
    row.metric(
        "Balance (|SMD|)",
        f"{metrics.mean_abs_smd:.3f}",
        border=True,
        height="stretch",
        help=f"Average absolute standardised mean difference across features. Below {SMD_GOOD} is "
        f"good, {SMD_GOOD}–{SMD_HIGH} moderate, {SMD_HIGH}+ poor.",
    )

    ui.ensure_choice(K.MATCH_VIEW, VIEWS, "Groups")
    detail = ui.card("match_detail")
    view = detail.segmented_control(
        "View",
        VIEWS,
        key=K.MATCH_VIEW,
        required=True,
        label_visibility="collapsed",
        persist_state="page",
    )
    with detail:
        _match_detail(ctx, metrics, view, size)

    _downloads(ctx, universe, match)


def _match_detail(ctx: AppContext, metrics, view: str, size: str) -> None:
    match, universe = ctx.match, ctx.universe
    shares = universe.share_map()
    if view == "Groups":
        left, right = st.columns(2)
        for col, title, regions in (
            (left, "Test", match["test_regions"]),
            (right, "Control", match["control_regions"]),
        ):
            with col:
                st.markdown(f"#### {title} regions")
                st.dataframe(
                    pd.DataFrame(
                        {
                            "Region": regions,
                            f"Share of {size} (%)": [shares.get(r) for r in regions],
                        }
                    ),
                    hide_index=True,
                    width="stretch",
                    column_config={
                        f"Share of {size} (%)": st.column_config.NumberColumn(format="%.1f")
                    },
                )
    elif view == "Balance":
        st.markdown("#### How alike the two groups are")
        st.caption("One dot per feature. The closer to zero, the more alike test and control are.")
        table = metrics.balance_table()
        table["Feature"] = table["Feature"].map(feature_label)
        st.plotly_chart(
            charts.balance_chart(table, SMD_GOOD, SMD_HIGH), theme=None, key="design_balance_chart"
        )
        props = {feature_label(f) for f in _proportion_features(universe)}
        shown = table.copy()
        for col in ("Test mean", "Control mean"):
            shown[col] = [
                f"{v * 100:.1f}%" if feat in props else f"{v:,.2f}"
                for feat, v in zip(shown["Feature"], shown[col])
            ]
        st.dataframe(
            shown,
            hide_index=True,
            width="stretch",
            column_config={
                "Abs SMD": st.column_config.NumberColumn(format="%.3f"),
                "Weighted contribution": st.column_config.NumberColumn(format="%.3f"),
                "Weight": st.column_config.NumberColumn(format="%d"),
            },
        )
        st.caption(
            "Abs SMD compares the population-weighted test and control averages for each feature, "
            "in standard deviations. Weights change which controls are chosen, not this measure."
        )
    else:
        if match.get("size_curve"):
            best = len(match["control_regions"])
            st.markdown("#### Balance by number of controls")
            st.plotly_chart(
                charts.size_curve_chart(match["size_curve"], best),
                theme=None,
                key="design_size_chart",
            )
            st.caption("Each control-group size was searched; the lowest distance was kept.")
        else:
            st.caption(
                "No search was run for these groups (picked manually or loaded from a file)."
            )
        st.metric(
            "Weighted structural distance",
            f"{metrics.weighted_structural_distance:.4f}",
            help="The objective the search minimises (uses your feature weights). Lower is better.",
        )


def _downloads(ctx: AppContext, universe, match: dict) -> None:
    design = collect_design(st.session_state, ctx.kpi_meta(), ctx.match_summary())
    market_raw = loaders.market_sheet(ctx.market) if ctx.basis == "demographics" else None
    table = assignments_table(
        universe, match["test_regions"], match["control_regions"], ctx.market, market_raw
    )
    row = st.container(horizontal=True, gap="small")
    row.download_button(
        "Save design file",
        data=design_to_json(design),
        file_name=design_filename(st.session_state.get(K.DESIGN_NAME) or ""),
        mime="application/json",
        on_click="ignore",
        type="primary",
        icon=":material/download:",
        key="design_save_main",
    )
    row.download_button(
        "Region assignments (.xlsx)",
        data=assignments_xlsx(table),
        file_name=f"geo_assignments_{(ctx.market or 'kpi').replace(' ', '_')}.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        on_click="ignore",
        icon=":material/table_view:",
        key="design_assign_xlsx",
        help="Every Adobe region with its Test / Control flag — for setting up the media plan.",
    )
    with row:
        ui.next_button("Next: validate this design", ui.TAB_VALIDATE, "design_next")


def render(ctx: AppContext) -> None:
    ui.page_header(
        "Design your test and control groups",
        "Pick the regions that will get the campaign. The app finds control regions that look "
        "like them, so the controls can show what would have happened without the campaign.",
        step="Step 1 of 4",
    )
    if ctx.universe is None:
        if ctx.basis == "kpi_history" and ctx.kpi is None:
            ui.need("KPI-history matching uses your KPI file — upload it in the sidebar.")
        elif ctx.universe_error:
            st.error(ctx.universe_error)
        return
    if ctx.basis == "kpi_history":
        _kpi_window(ctx)
    for note in ctx.universe.notes:
        st.caption(note)
    if ctx.match_problem:
        st.warning(ctx.match_problem + " Switch the sidebar back, or build new groups below.")

    setup, settings, picks = _inputs(ctx)
    labels = {
        "pick_test": "Find matched controls",
        "pick_both": "Use these groups",
        "rules": "Build groups",
    }
    ready = {
        "pick_test": bool(picks.get("test")),
        "pick_both": bool(picks.get("test")) and bool(picks.get("control")),
        "rules": True,
    }[setup]
    if st.button(
        labels[setup], type="primary", disabled=not ready, icon=":material/join:", key="design_run"
    ):
        _run(ctx, setup, settings, picks)
    if not ready:
        st.caption(
            "Choose the test regions"
            + (" and control regions" if setup == "pick_both" else "")
            + " to continue."
        )
    if ctx.match_ok:
        _results(ctx)

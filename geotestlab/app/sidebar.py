"""Sidebar (data, regions, design file), the status bar and the shared AppContext."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from html import escape

import pandas as pd
import streamlit as st

from geotestlab.app import loaders, ui
from geotestlab.app.analysis_flow import AnalysisFrame, PeriodFlag, period_flags
from geotestlab.app.design_file import (
    DesignFileError,
    design_filename,
    design_to_json,
    parse_design,
)
from geotestlab.app.matching_flow import (
    GroupMetrics,
    MatchingError,
    Universe,
    evaluate_groups,
)
from geotestlab.app.state import (
    EXCLUDED_FROM_DESIGN,
    K,
    apply_design,
    clear_results,
    collect_design,
    flash,
)
from geotestlab.data.exceptions import (
    MissingIdentifierColumnsError,
    NoRetainedKPIObservationsError,
    NoValidDateColumnsError,
    UnreadableWorkbookError,
    UnresolvedAggregationColumnError,
    UnresolvedMetricColumnError,
)
from geotestlab.data.models import ParsedKPIData
from geotestlab.validation import get_frequency_config

BASIS_LABELS = {"demographics": "Demographics", "kpi_history": "KPI history"}
FREQ_LABELS = {"weekly": "Weekly", "daily": "Daily"}
BRAND = """
<div class="gtl-brand">
  <span class="tile"></span>
  <span><div class="name">GeoTestLab</div><div class="sub">Design, validate and measure geo tests</div></span>
</div>
"""


@dataclass
class KPIData:
    name: str
    size: int
    sha256: str
    parsed: ParsedKPIData
    region_column: str
    metric_column: str | None

    @property
    def long_df(self) -> pd.DataFrame:
        return self.parsed.data

    @property
    def metrics(self) -> list[str]:
        return sorted(self.parsed.data["metric_name"].astype(str).unique().tolist())

    def dates(self, metric: str) -> list[date]:
        rows = self.parsed.data[self.parsed.data["metric_name"].astype(str) == str(metric)]
        return [pd.Timestamp(d).date() for d in sorted(pd.to_datetime(rows["date"]).unique())]


@dataclass
class AppContext:
    kpi: KPIData | None = None
    kpi_error: str | None = None
    metric: str | None = None
    frequency: str = "weekly"
    freq_blocked: bool = False
    excluded: list[date] = field(default_factory=list)
    flags: list[PeriodFlag] = field(default_factory=list)
    basis: str = "demographics"
    market: str | None = None
    geo_level: str | None = None
    universe: Universe | None = None
    universe_error: str | None = None
    match: dict | None = None
    match_problem: str | None = None
    _frame: AnalysisFrame | None = None
    _metrics: GroupMetrics | None = None

    @property
    def freq_config(self):
        return get_frequency_config(self.frequency)

    @property
    def match_ok(self) -> bool:
        return self.match is not None and self.match_problem is None and self.universe is not None

    def excluded_iso(self) -> tuple[str, ...]:
        return tuple(sorted(d.isoformat() for d in self.excluded))

    def kpi_meta(self) -> dict:
        if self.kpi is None:
            return {}
        return {
            "name": self.kpi.name,
            "sha256": self.kpi.sha256,
            "region_column": self.kpi.region_column,
            "metric_column": self.kpi.metric_column,
        }

    def analysis_frame(self) -> AnalysisFrame | None:
        """KPI data mapped onto the current geography (None until data + regions exist)."""
        if self._frame is not None:
            return self._frame
        if self.kpi is None or self.metric is None or self.universe is None:
            return None
        self._frame = loaders.analysis_frame(
            self.kpi.sha256,
            self.kpi.region_column,
            self.kpi.metric_column,
            self.kpi.long_df,
            self.metric,
            self.basis,
            self.market,
            self.geo_level,
            self.excluded_iso(),
        )
        return self._frame

    def match_metrics(self) -> GroupMetrics | None:
        if not self.match_ok:
            return None
        if self._metrics is None:
            known = set(self.universe.regions)
            test = [r for r in self.match["test_regions"] if r in known]
            control = [r for r in self.match["control_regions"] if r in known]
            pool = [r for r in self.match.get("control_pool") or [] if r in known]
            if not test or not control:
                return None
            self._metrics = evaluate_groups(
                self.universe, test, control, self.match.get("weights") or {}, pool or None
            )
        return self._metrics

    def match_summary(self) -> dict:
        metrics = self.match_metrics()
        if metrics is None:
            return {}
        return {
            "weighted_structural_distance": round(metrics.weighted_structural_distance, 6),
            "mean_abs_smd": round(metrics.mean_abs_smd, 6),
            "test_share_pct": round(metrics.test_share, 3),
            "control_share_pct": round(metrics.control_share, 3),
        }


# ---------------------------------------------------------------------------
# Callbacks (run before the script reruns, so they may set widget values)
# ---------------------------------------------------------------------------
def _on_data_change() -> None:
    clear_results(st.session_state)


def _on_universe_change() -> None:
    clear_results(st.session_state, match=True)
    for key in (
        K.TEST,
        K.CTRL,
        K.CTRL_EXCLUDE,
        K.RULE_EXCL_BOTH,
        K.RULE_FORCE_TEST,
        K.RULE_NEVER_TEST,
        K.RULE_FORCE_CTRL,
        K.RULE_NEVER_CTRL,
        K.POOL_RANGE,
    ):
        st.session_state.pop(key, None)
    st.session_state[K.WEIGHTS] = {}
    st.session_state[K.WEIGHTS_NONCE] = int(st.session_state.get(K.WEIGHTS_NONCE, 0)) + 1


def _on_design_upload() -> None:
    uploaded = st.session_state.get(K.DESIGN_UPLOAD)
    if uploaded is None:
        return
    try:
        design = parse_design(uploaded.getvalue())
    except DesignFileError as exc:
        flash(st.session_state, "error", f"Couldn't load **{uploaded.name}**: {exc}")
        return
    apply_design(st.session_state, design)
    name = design.get("name") or uploaded.name
    n_test = len(design["matching"]["test_regions"])
    n_ctrl = len(design["matching"]["control_regions"])
    groups = f" with {n_test} test and {n_ctrl} control regions" if n_test and n_ctrl else ""
    flash(st.session_state, "success", f"Loaded design **{name}**{groups}. Settings restored.")
    ui.goto(ui.TAB_DESIGN)


# ---------------------------------------------------------------------------
# Sections
# ---------------------------------------------------------------------------
def _kpi_section(ctx: AppContext) -> None:
    state = st.session_state
    st.subheader("Data", anchor=False)
    uploaded = st.file_uploader(
        "KPI file (Adobe Analytics export, .xlsx)",
        type=["xlsx"],
        key=K.KPI_FILE,
        on_change=_on_data_change,
        help=(
            "One row per region and KPI, one column per week (or day). Simple layout: "
            "region | metric | dates. Multi-level layout: key | region levels… | Metric | "
            "dates. See the Help tab."
        ),
    )
    if uploaded is None:
        st.caption("Upload a KPI file to validate and measure a test.")
        if loaders.SAMPLE_KPI_PATH.exists():
            st.download_button(
                "Sample KPI file (synthetic)",
                data=loaders.SAMPLE_KPI_PATH.read_bytes(),
                file_name=loaders.SAMPLE_KPI_PATH.name,
                on_click="ignore",
                icon=":material/description:",
                type="tertiary",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
        return

    raw = uploaded.getvalue()
    sha = loaders.sha256(raw)
    try:
        cols = loaders.kpi_columns(raw)
    except Exception as exc:  # unreadable workbook
        ctx.kpi_error = f"This file couldn't be read as an Excel workbook ({exc})."
        st.error(ctx.kpi_error)
        return
    region_col, metric_col = None, None
    id_cols = cols["id_columns"]
    if len(id_cols) > 2:
        candidates = id_cols[1:]
        columns_box = st.expander("File columns", icon=":material/view_column:")
        ui.ensure_choice(K.KPI_METRIC_COL, candidates, cols["metric_column"] or candidates[-1])
        metric_col = columns_box.selectbox(
            "Metric-name column",
            candidates,
            key=K.KPI_METRIC_COL,
            on_change=_on_data_change,
            persist_state="page",
        )
        region_options = [c for c in candidates if c != metric_col]
        ui.ensure_choice(K.KPI_REGION_COL, region_options, region_options[0])
        region_col = columns_box.selectbox(
            "Region column",
            region_options,
            key=K.KPI_REGION_COL,
            on_change=_on_data_change,
            persist_state="page",
            help="The level to add the KPI up to — use the level your regions are matched at.",
        )
    try:
        parsed = loaders.parse_kpi(raw, region_col, metric_col)
    except (
        UnreadableWorkbookError,
        MissingIdentifierColumnsError,
        NoValidDateColumnsError,
        NoRetainedKPIObservationsError,
        UnresolvedAggregationColumnError,
        UnresolvedMetricColumnError,
        ValueError,
    ) as exc:
        ctx.kpi_error = str(exc)
        st.error(f"This KPI file can't be used: {exc}")
        return

    ctx.kpi = KPIData(
        name=uploaded.name,
        size=len(raw),
        sha256=sha,
        parsed=parsed,
        region_column=region_col or (id_cols[0] if id_cols else "Region"),
        metric_column=metric_col or (id_cols[1] if len(id_cols) > 1 else None),
    )
    metrics = ctx.kpi.metrics
    replaced = ui.ensure_choice(K.METRIC, metrics, metrics[0])
    if replaced:
        st.warning(f"The design's KPI “{replaced}” isn't in this file.")
    ctx.metric = st.selectbox(
        "KPI to analyse", metrics, key=K.METRIC, on_change=_on_data_change, persist_state="page"
    )

    # Frequency: default to what the dates look like; a design's choice wins.
    inferred = parsed.quality.inferred_frequency
    if state.get(K.FREQ_FOR) == EXCLUDED_FROM_DESIGN and state.get(K.FREQ) in FREQ_LABELS:
        state[K.FREQ_FOR] = sha
    elif state.get(K.FREQ_FOR) != sha:
        state[K.FREQ] = inferred if inferred in FREQ_LABELS else "weekly"
        state[K.FREQ_FOR] = sha
    ui.ensure_choice(K.FREQ, list(FREQ_LABELS), "weekly")
    ctx.frequency = (
        st.segmented_control(
            "Data frequency",
            list(FREQ_LABELS),
            format_func=FREQ_LABELS.get,
            key=K.FREQ,
            on_change=_on_data_change,
            required=True,
            persist_state="page",
            help="Detected from the gaps between dates. Weekly data uses a 1-week lag; daily a 7-day lag.",
        )
        or "weekly"
    )
    if inferred in FREQ_LABELS and inferred != ctx.frequency:
        st.warning(
            f"The dates look **{inferred}**, but {ctx.frequency} is selected. Lags and test "
            "windows will be wrong unless the data really is "
            f"{ctx.frequency}."
        )
        ctx.freq_blocked = not st.checkbox(
            "I understand — keep this frequency", key=K.FREQ_ACK, persist_state="page"
        )

    # Excluded dates: tracking outages are pre-selected; a design's choice wins.
    all_dates = ctx.kpi.dates(ctx.metric)
    ctx.flags = period_flags(ctx.kpi.long_df, ctx.metric)
    reasons = list(dict.fromkeys(f.reason for f in ctx.flags))
    signature = f"{sha}|{ctx.metric}"
    if state.get(K.EXCLUDED_FOR) == EXCLUDED_FROM_DESIGN:
        ui.ensure_multi(K.EXCLUDED, all_dates)
        state[K.EXCLUDED_FOR] = signature
    elif state.get(K.EXCLUDED_FOR) != signature:
        state[K.EXCLUDED] = [f.date for f in ctx.flags if f.auto_exclude]
        state[K.EXCLUDED_FOR] = signature
    else:
        ui.ensure_multi(K.EXCLUDED, all_dates)

    quality = parsed.quality
    first, last = (all_dates[0], all_dates[-1]) if all_dates else (None, None)
    st.caption(
        f"{len(quality.raw_regions):,} regions · {len(metrics)} KPI(s) · {len(all_dates)} dates  \n"
        f"{ui.fmt_range(first, last)}"
    )
    attention = bool(ctx.flags) or bool(quality.warnings)
    with st.expander("Data checks", expanded=attention, icon=":material/fact_check:"):
        for warning in quality.warnings:
            st.warning(warning)
            if "duplicate" in warning:
                st.caption(
                    "Rows like these are added together, which is right when the file lists "
                    "smaller areas than the region column you chose."
                )
        if quality.missing_dates:
            st.caption(
                f"{len(quality.missing_dates)} expected date(s) are missing from the file, e.g. "
                + ", ".join(ui.fmt_date(d) for d in quality.missing_dates[:5])
            )
        ctx.excluded = st.multiselect(
            "Leave these dates out of every analysis",
            all_dates,
            key=K.EXCLUDED,
            format_func=ui.fmt_date,
            on_change=_on_data_change,
            persist_state="page",
            help="Dates that look like tracking outages are pre-selected. Add any others with known data problems.",
        )
        st.caption(
            f"{len(ctx.flags)} date(s) flagged as possible tracking problems: "
            f"{'; '.join(reasons[:3])}."
            if ctx.flags
            else "No tracking outages detected."
        )
        dropped = (
            quality.observations_dropped_missing_kpi + quality.observations_dropped_non_numeric_kpi
        )
        if dropped:
            st.caption(f"{dropped:,} empty or non-numeric KPI cells were ignored.")
        if parsed.rejected_rows is not None and len(parsed.rejected_rows):
            st.download_button(
                "Ignored cells (.csv)",
                data=parsed.rejected_rows.to_csv(index=False).encode("utf-8"),
                file_name="kpi_ignored_cells.csv",
                mime="text/csv",
                on_click="ignore",
                type="tertiary",
                icon=":material/download:",
            )
        ctx._mapping_slot = st.container()


def _regions_section(ctx: AppContext) -> None:
    st.subheader("Regions", anchor=False)
    ui.ensure_choice(K.BASIS, list(BASIS_LABELS), "demographics")
    ctx.basis = st.radio(
        "Match regions on",
        list(BASIS_LABELS),
        format_func=BASIS_LABELS.get,
        key=K.BASIS,
        horizontal=True,
        on_change=_on_universe_change,
        persist_state="page",
        help=(
            "**Demographics** matches on population profile (age, gender, social grade…) from the "
            "built-in population workbook.\n\n**KPI history** matches on the shape of each "
            "region's own KPI trend — use it when your regions aren't in the population workbook."
        ),
    )
    if ctx.basis == "demographics":
        try:
            markets = loaders.workbook_markets()
        except Exception as exc:
            ctx.universe_error = f"The built-in population workbook couldn't be read ({exc})."
            st.error(ctx.universe_error)
            return
        replaced = ui.ensure_choice(K.MARKET, markets, "UK" if "UK" in markets else markets[0])
        if replaced:
            st.warning(f"Market “{replaced}” from the design isn't in the population workbook.")
        ctx.market = st.selectbox(
            "Market", markets, key=K.MARKET, on_change=_on_universe_change, persist_state="page"
        )
        levels = loaders.geography_levels(ctx.market)
        replaced = ui.ensure_choice(K.GEO_LEVEL, levels, levels[0])
        if replaced:
            st.warning(f"Geography level “{replaced}” isn't available for {ctx.market}.")
        ctx.geo_level = st.selectbox(
            "Geography level",
            levels,
            key=K.GEO_LEVEL,
            on_change=_on_universe_change,
            persist_state="page",
            help="The unit you'll run media in — e.g. TV region.",
        )
        try:
            ctx.universe = loaders.demographic_universe(ctx.market, ctx.geo_level)
        except Exception as exc:
            ctx.universe_error = f"The {ctx.market} sheet couldn't be prepared ({exc})."
            st.error(ctx.universe_error)
        else:
            st.caption(
                f"{len(ctx.universe.regions)} regions · {len(ctx.universe.features)} demographic features"
            )
    else:
        if ctx.kpi is None:
            st.caption("Regions come from your KPI file — upload it above.")
            return
        ctx.market = None
        ctx.geo_level = ctx.kpi.region_column
        st.caption(f"Regions are the **{ctx.geo_level}** values in your KPI file.")


def _build_kpi_universe(ctx: AppContext) -> None:
    """KPI-history universe; its matching window lives on the Design tab."""
    state = st.session_state
    dates = ctx.kpi.dates(ctx.metric)
    if len(dates) < 2:
        ctx.universe_error = "The KPI file needs at least two dates for KPI-history matching."
        return
    ui.ensure_range(K.KP_WINDOW, dates, (dates[0], dates[-1]))
    window = state[K.KP_WINDOW]
    try:
        ctx.universe = loaders.kpi_history_universe(
            ctx.kpi.sha256,
            ctx.kpi.region_column,
            ctx.kpi.metric_column,
            ctx.kpi.parsed.regional_dataset,
            ctx.metric,
            (window[0].isoformat(), window[1].isoformat()),
            ctx.excluded_iso(),
            ctx.geo_level,
        )
    except MatchingError as exc:
        ctx.universe_error = str(exc)


def _check_match(ctx: AppContext) -> None:
    match = st.session_state.get(K.MATCH)
    ctx.match = match
    if not match or ctx.universe is None:
        return
    if match.get("basis") != ctx.basis:
        ctx.match_problem = (
            f"These groups were built on {BASIS_LABELS.get(match.get('basis'), '?')}; the sidebar "
            f"is set to {BASIS_LABELS[ctx.basis]}."
        )
    elif ctx.basis == "demographics" and (
        match.get("market") != ctx.market or match.get("geo_level") != ctx.geo_level
    ):
        ctx.match_problem = (
            f"These groups are for {match.get('market')} · {match.get('geo_level')}; the sidebar "
            f"is set to {ctx.market} · {ctx.geo_level}."
        )
    else:
        known = set(ctx.universe.regions)
        if not any(r in known for r in match["test_regions"]) or not any(
            r in known for r in match["control_regions"]
        ):
            ctx.match_problem = (
                "None of the design's test or control regions exist in the current data."
            )


def _mapping_note(ctx: AppContext) -> None:
    slot = getattr(ctx, "_mapping_slot", None)
    if slot is None or ctx.basis != "demographics":
        return
    frame = ctx.analysis_frame()
    if frame is None:
        return
    with slot:
        n_raw, n_unmapped = len(frame.raw_regions), len(frame.unmapped_raw)
        st.caption(f"{n_raw - n_unmapped} of {n_raw} KPI regions map to a {ctx.geo_level} region.")
        if n_unmapped:
            shown = ", ".join(frame.unmapped_raw[:8]) + ("…" if n_unmapped > 8 else "")
            st.caption(f"Not mapped (left out): {shown}")


def _design_section(ctx: AppContext) -> None:
    state = st.session_state
    st.subheader("Design file", anchor=False)
    st.file_uploader(
        "Load a saved design (.json)",
        type=["json"],
        key=K.DESIGN_UPLOAD,
        on_change=_on_design_upload,
        help="Restores your regions, groups and every analysis setting. Upload the KPI file too.",
    )
    loaded = state.get(K.LOADED_DESIGN)
    if loaded and ctx.kpi is not None:
        saved_sha = (loaded.get("data") or {}).get("kpi_file_sha256")
        if saved_sha and saved_sha != ctx.kpi.sha256:
            saved_name = (loaded.get("data") or {}).get("kpi_file_name") or "another file"
            st.caption(
                f":orange[:material/warning:] This design was saved with a different KPI file "
                f"({saved_name}). Fine if it's a newer export — results will reflect the new data."
            )
    st.text_input(
        "Design name",
        key=K.DESIGN_NAME,
        placeholder="e.g. Q3 TV test – North",
        persist_state="page",
    )
    with st.expander("Notes", icon=":material/edit_note:"):
        st.text_area(
            "Notes",
            key=K.DESIGN_NOTES,
            label_visibility="collapsed",
            placeholder="Campaign, owner, anything to remember…",
            persist_state="page",
        )
    design = collect_design(state, ctx.kpi_meta(), ctx.match_summary())
    st.download_button(
        "Save design file",
        data=design_to_json(design),
        file_name=design_filename(state.get(K.DESIGN_NAME) or ""),
        mime="application/json",
        on_click="ignore",
        icon=":material/download:",
        width="stretch",
        type="primary" if ctx.match_ok else "secondary",
        key="sb_save_design",
        help="Your regions, groups and settings — never the KPI data.",
    )


def _status_items(ctx: AppContext) -> list[tuple[str, str, bool]]:
    """(label, value, done) for each step of the test, from the current session."""
    state = st.session_state
    items = [("Data", str(ctx.metric) if ctx.kpi else "No KPI file yet", bool(ctx.kpi))]
    if ctx.match_ok:
        m = ctx.match
        items.append(
            ("Groups", f"{len(m['test_regions'])} test · {len(m['control_regions'])} control", True)
        )
    else:
        items.append(("Groups", "Not chosen", False))
    validation = state.get(K.VALIDATION)
    if validation:
        first = next((r for r in validation["runs"] if r.ok), None)
        rating = first.result.get("counterfactual_reliability") if first else None
        items.append(("Validation", ui.rating_parts(rating)[0] if first else "No result", True))
    else:
        items.append(("Validation", "Not run", False))
    impact = state.get(K.IMPACT)
    if impact:
        first = next((r for r in impact["runs"] if r.ok), None)
        uplift = ui.fmt_pct(first.result.get("uplift_pct"), signed=True) if first else "—"
        items.append(("Impact", f"{uplift} (your controls)", True))
    else:
        items.append(("Impact", "Not measured", False))
    bayes = state.get(K.BAYES)
    if bayes:
        items.append(("Bayesian TBR", f"{bayes['prob_pos']:.0%} chance of uplift", True))
    else:
        items.append(("Bayesian TBR", "Not run", False))
    return items


def render_status_bar(ctx: AppContext) -> None:
    """One bar over the tabs: what is loaded and how far the test has got."""
    cells = "".join(
        f'<div class="{"done" if done else "todo"}" title="{escape(value)}">'
        f'<div class="k"><span class="dot"></span>{escape(label)}</div>'
        f'<div class="v">{escape(value)}</div></div>'
        for label, value, done in _status_items(ctx)
    )
    st.html(f'<div class="gtl-status">{cells}</div>')


def render_sidebar() -> AppContext:
    ctx = AppContext()
    with st.sidebar:
        st.html(BRAND)
        _kpi_section(ctx)
        st.divider()
        _regions_section(ctx)
    if ctx.basis == "kpi_history" and ctx.kpi is not None and ctx.metric is not None:
        _build_kpi_universe(ctx)
        if ctx.universe_error:
            with st.sidebar:
                st.error(ctx.universe_error)
        elif ctx.universe is not None:
            with st.sidebar:
                st.caption(f"{len(ctx.universe.regions)} regions with complete KPI history")
    _check_match(ctx)
    _mapping_note(ctx)
    with st.sidebar:
        st.divider()
        _design_section(ctx)
    return ctx

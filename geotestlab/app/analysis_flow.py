"""Validation and impact orchestration (pure; no Streamlit).

Maps the uploaded KPI file onto the matching geography, applies excluded
dates, and runs the counterfactual methods through the Streamlit-free
``geotestlab.validation.run_validation`` service:

- ``matched`` — Elastic Net over your chosen control group;
- ``data_optimised`` — LASSO choosing from every non-test region;
- ``data_optimised_excl`` — the same, without the regions you excluded from
  the control pool (only when you excluded some).
"""

from __future__ import annotations

import io
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import date

import numpy as np
import pandas as pd

from geotestlab.data.mapping import build_region_mapping
from geotestlab.data.models import compute_mapping_report
from geotestlab.data.period_quality import compute_period_quality
from geotestlab.matching import ADOBE_COL
from geotestlab.validation import get_frequency_config, run_validation
from geotestlab.validation.metrics import _is_valid_number
from geotestlab.validation.models import ValidationConfig, ValidationPeriods

METHOD_LABELS = {
    "matched": "Your control group",
    "data_optimised": "Data-optimised controls",
    "data_optimised_excl": "Data-optimised, excluded regions removed",
}
METHOD_HELP = {
    "matched": (
        "Elastic Net regression of the test regions' KPI on the KPI of the control regions "
        "you chose in step 1. Some controls may get a zero weight."
    ),
    "data_optimised": (
        "LASSO regression that picks its own controls from every non-test region in the KPI "
        "file. A useful cross-check on your matched controls."
    ),
    "data_optimised_excl": (
        "As data-optimised, but never using the regions you excluded from the control pool."
    ),
}
MODEL_FOR_METHOD = {"matched": "enet", "data_optimised": "lasso", "data_optimised_excl": "lasso"}

POWER_TARGET = 0.80
POWER_ALPHA = 0.05


# ---------------------------------------------------------------------------
# KPI -> geography mapping
# ---------------------------------------------------------------------------
def region_lookup(market_raw: pd.DataFrame | None, geo_col: str) -> dict[str, str]:
    """Adobe Analytics region name -> geography value, from the population workbook."""
    if market_raw is None or ADOBE_COL not in market_raw.columns or geo_col not in market_raw:
        return {}
    pairs = market_raw[[ADOBE_COL, geo_col]].dropna()
    return dict(
        zip(pairs[ADOBE_COL].astype(str).str.strip(), pairs[geo_col].astype(str).str.strip())
    )


@dataclass
class AnalysisFrame:
    """The KPI series mapped to the matching geography: columns date, region, kpi."""

    agg_df: pd.DataFrame
    raw_regions: list[str]
    unmapped_raw: list[str]
    covered: list[str]
    dates: list[pd.Timestamp]

    @property
    def regions(self) -> list[str]:
        return sorted(self.agg_df["region"].astype(str).unique().tolist())


def build_analysis_frame(
    long_df: pd.DataFrame,
    metric: str,
    valid_regions: Iterable[str],
    lookup: dict[str, str],
    excluded_dates: Iterable = (),
) -> AnalysisFrame:
    """Map raw KPI regions to the geography, sum per (date, region), drop excluded dates."""
    metric_df = long_df[long_df["metric_name"].astype(str) == str(metric)].copy()
    mapped = build_region_mapping(metric_df, sorted({str(r) for r in valid_regions}), lookup)
    report = compute_mapping_report(mapped)
    matched = mapped[mapped["region"].notna()]
    agg = matched.groupby(["date", "region"], as_index=False)["kpi"].sum()
    agg["date"] = pd.to_datetime(agg["date"]).dt.normalize()
    excluded = {pd.Timestamp(d).normalize() for d in excluded_dates}
    if excluded:
        agg = agg[~agg["date"].isin(excluded)]
    agg = agg.sort_values(["region", "date"]).reset_index(drop=True)
    return AnalysisFrame(
        agg_df=agg,
        raw_regions=list(report.raw_regions),
        unmapped_raw=list(report.unmapped_regions),
        covered=sorted(agg["region"].astype(str).unique().tolist()),
        dates=sorted(agg["date"].unique().tolist()),
    )


@dataclass(frozen=True)
class PeriodFlag:
    date: date
    reason: str
    auto_exclude: bool


def period_flags(long_df: pd.DataFrame, metric: str) -> list[PeriodFlag]:
    """Dates that look like tracking outages for one metric (pre-selected for exclusion)."""
    metric_df = long_df[long_df["metric_name"].astype(str) == str(metric)]
    if metric_df.empty:
        return []
    wide = metric_df.pivot_table(index="region_raw", columns="date", values="kpi", aggfunc="sum")
    report = compute_period_quality(wide)
    auto = set(report.definite_outage_dates) | set(report.missing_period_dates)
    flags = []
    for row in report.rows:
        if row.reasons:
            flags.append(
                PeriodFlag(
                    date=pd.Timestamp(row.date).date(),
                    reason="; ".join(row.reasons),
                    auto_exclude=row.date in auto,
                )
            )
    return flags


def observed_periods(dates: Sequence[pd.Timestamp], start, end) -> int:
    if start is None or end is None:
        return 0
    s, e = pd.Timestamp(start), pd.Timestamp(end)
    return int(sum(1 for d in dates if s <= pd.Timestamp(d) <= e))


# ---------------------------------------------------------------------------
# Method runs
# ---------------------------------------------------------------------------
@dataclass
class MethodRun:
    key: str
    controls_offered: list[str]
    result: dict | None = None
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    blockers: list[str] = field(default_factory=list)
    insufficient: bool = False

    @property
    def label(self) -> str:
        return METHOD_LABELS[self.key]

    @property
    def ok(self) -> bool:
        return self.result is not None and not self.blockers


@dataclass
class RunSettings:
    frequency: str
    pre_start: pd.Timestamp
    pre_end: pd.Timestamp
    test_start: pd.Timestamp | None
    test_end: pd.Timestamp | None
    use_post: bool
    post_start: pd.Timestamp | None
    post_end: pd.Timestamp | None
    window_periods: int
    min_training_periods: int
    lagged_controls: bool


def run_methods(
    agg_df: pd.DataFrame,
    test_regions: Sequence[str],
    control_regions: Sequence[str],
    excluded_controls: Sequence[str],
    settings: RunSettings,
) -> list[MethodRun]:
    """Run every applicable counterfactual method and return one MethodRun each."""
    freq_config = get_frequency_config(settings.frequency)
    available = set(agg_df["region"].astype(str).unique())
    test = [str(r) for r in test_regions]
    non_test = sorted(r for r in available if r not in set(test))
    plan: list[tuple[str, list[str]]] = [
        ("matched", [str(r) for r in control_regions if str(r) in available])
    ]
    if len(non_test) >= 2:
        plan.append(("data_optimised", non_test))
    excluded = {str(r) for r in excluded_controls} & available
    if excluded:
        candidates = [r for r in non_test if r not in excluded]
        if len(candidates) >= 2:
            plan.append(("data_optimised_excl", candidates))

    periods = ValidationPeriods(
        pre_start=pd.Timestamp(settings.pre_start),
        pre_end=pd.Timestamp(settings.pre_end),
        test_start=pd.Timestamp(settings.test_start) if settings.test_start is not None else None,
        test_end=pd.Timestamp(settings.test_end) if settings.test_end is not None else None,
        use_post=bool(settings.use_post),
        post_start=pd.Timestamp(settings.post_start) if settings.use_post else None,
        post_end=pd.Timestamp(settings.post_end) if settings.use_post else None,
    )
    runs = []
    for key, controls in plan:
        run = MethodRun(key=key, controls_offered=controls)
        if not controls:
            run.blockers.append("None of the control regions have KPI data in this file.")
            runs.append(run)
            continue
        config = ValidationConfig(
            method_name=MODEL_FOR_METHOD[key],
            compute_uplift=True,
            placebo_length_periods=int(settings.window_periods),
            min_training_periods=int(settings.min_training_periods),
            include_lagged_controls=bool(settings.lagged_controls),
            time_series_frequency=settings.frequency,
            frequency_config=freq_config,
        )
        result = run_validation(agg_df, controls, test, config, periods)
        run.warnings = list(result.warnings)
        run.errors = list(result.errors)
        run.blockers = list(result.blockers)
        run.insufficient = bool(result.insufficient_pre_period)
        if result.ok and result.summary is not None:
            run.result = result.summary
        runs.append(run)
    return runs


# ---------------------------------------------------------------------------
# Detectability (empirical MDE from placebo windows)
# ---------------------------------------------------------------------------
def compute_power_curve(placebo_uplift_pcts, effect_grid_pct=None, alpha=POWER_ALPHA):
    """Empirical power curve from placebo (fake-test) uplift percentages.

    Injecting a true effect of +x% into a placebo window shifts its measured
    uplift-% in closed form (the model is trained before the window):
    ``measured = placebo * (1 + x/100) + x`` (mirror image for declines).
    Detection = beyond the one-sided (1 - alpha) placebo quantile. Returns an
    empty frame with fewer than 5 valid placebo windows.
    """
    values = [] if placebo_uplift_pcts is None else list(placebo_uplift_pcts)
    pcts = np.asarray([p for p in values if _is_valid_number(p)], float)
    if len(pcts) < 5:
        return pd.DataFrame(columns=["effect_pct", "power_lift", "power_drop"])
    if effect_grid_pct is None:
        effect_grid_pct = np.round(np.arange(0.5, 30.0 + 1e-9, 0.5), 2)
    thr_hi = np.percentile(pcts, (1.0 - alpha) * 100)
    thr_lo = np.percentile(pcts, alpha * 100)
    rows = []
    for x in effect_grid_pct:
        rows.append(
            {
                "effect_pct": float(x),
                "power_lift": float(np.mean(pcts * (1 + x / 100) + x > thr_hi)),
                "power_drop": float(np.mean(pcts * (1 - x / 100) - x < thr_lo)),
            }
        )
    return pd.DataFrame(rows)


def find_mde(power_df: pd.DataFrame, column: str, target: float = POWER_TARGET) -> float | None:
    if power_df is None or power_df.empty or column not in power_df.columns:
        return None
    hit = power_df[power_df[column] >= target]
    return float(hit["effect_pct"].iloc[0]) if not hit.empty else None


def n_valid(values) -> int:
    return len([v for v in (values if values is not None else []) if _is_valid_number(v)])


# ---------------------------------------------------------------------------
# Small readers over a validation summary dict
# ---------------------------------------------------------------------------
def number(value) -> float | None:
    return float(value) if _is_valid_number(value) else None


def p_value_text(res: dict, decimals: int = 3) -> str:
    """Empirical placebo p-value; '< 1/n' when the effect beat every fake test.

    With n fake tests the empirical p-value can't resolve below about 1/n, so
    a computed 0 is shown as '< 1/n' rather than an overconfident '0.000'.
    """
    p = number(res.get("placebo_p_value_two_sided"))
    n = n_valid(res.get("placebo_uplift_pcts"))
    if p is None:
        return "—"
    if n and p < 1 / n:
        return f"< {1 / n:.{decimals}f}"
    return f"{p:.{decimals}f}"


def series_frame(res: dict) -> pd.DataFrame:
    """Actual vs counterfactual for every period in a method result."""
    parts = [
        pd.DataFrame(
            {
                "Date": res["dates_pre"],
                "Period": "Pre-period",
                "Actual": list(res["y_pre"]),
                "Counterfactual": list(res["y_pred_pre"]),
            }
        )
    ]
    if res.get("dates_test"):
        parts.append(
            pd.DataFrame(
                {
                    "Date": res["dates_test"],
                    "Period": "Test",
                    "Actual": list(res["y_test_actual"]),
                    "Counterfactual": list(res["y_pred_test"]),
                }
            )
        )
    if res.get("dates_post"):
        parts.append(
            pd.DataFrame(
                {
                    "Date": res["dates_post"],
                    "Period": "Post-test",
                    "Actual": list(res["y_post_actual"]),
                    "Counterfactual": list(res["y_post_pred"]),
                }
            )
        )
    frame = pd.concat(parts, ignore_index=True)
    frame["Date"] = pd.to_datetime(frame["Date"])
    frame["Difference"] = frame["Actual"] - frame["Counterfactual"]
    return frame


def comparison_table(runs: Sequence[MethodRun], include_impact: bool) -> pd.DataFrame:
    """Side-by-side diagnostics for every method that produced a result."""

    def pct(v, d=1):
        v = number(v)
        return "—" if v is None else f"{v:.{d}f}%"

    def num(v, d=2):
        v = number(v)
        return "—" if v is None else f"{v:,.{d}f}"

    def rng(lo, hi):
        lo, hi = number(lo), number(hi)
        return "—" if lo is None or hi is None else f"{lo:.1f}% to {hi:.1f}%"

    rows: list[tuple[str, str, callable]] = [
        ("Control selection", "Controls offered", lambda r: str(r["n_candidates"])),
        ("Control selection", "Controls used by the model", lambda r: str(r["n_selected"])),
        ("Pre-period fit", "Correlation", lambda r: num(r.get("corr"), 3)),
        ("Pre-period fit", "R²", lambda r: num(r.get("r2"), 3)),
        ("Pre-period fit", "sMAPE (in-sample)", lambda r: pct(r.get("smape"))),
        ("Out-of-sample checks", "Validation sMAPE", lambda r: pct(r.get("holdout_smape_mean"))),
        (
            "Out-of-sample checks",
            "Validation error risk",
            lambda r: r.get("rolling_validation_error_risk", "—"),
        ),
        ("Out-of-sample checks", "Average bias", lambda r: pct(r.get("rolling_bias_pct_mean"))),
        ("Out-of-sample checks", "Bias risk", lambda r: r.get("rolling_bias_risk", "—")),
        (
            "Out-of-sample checks",
            "Overfitting gap (pp)",
            lambda r: num(r.get("overfit_gap_smape"), 1),
        ),
        ("Out-of-sample checks", "Overfitting risk", lambda r: r.get("overfitting_risk", "—")),
        ("Out-of-sample checks", "Durbin-Watson", lambda r: num(r.get("dw_stat"), 2)),
        (
            "Out-of-sample checks",
            "Autocorrelation risk",
            lambda r: r.get("autocorrelation_risk", "—"),
        ),
        ("Placebo tests", "Placebo windows", lambda r: str(len(r.get("placebos") or []))),
        (
            "Placebo tests",
            "Median placebo uplift",
            lambda r: pct(r.get("median_placebo_uplift_pct")),
        ),
        (
            "Placebo tests",
            "95% placebo range",
            lambda r: rng(r.get("placebo_range_lower_pct"), r.get("placebo_range_upper_pct")),
        ),
        (
            "Overall",
            "Counterfactual confidence",
            lambda r: r.get("counterfactual_reliability", "—"),
        ),
        ("Overall", "Key issues", lambda r: r.get("reliability_drivers", "—")),
    ]
    if include_impact:
        rows += [
            ("Test impact", "Observed uplift", lambda r: num(r.get("uplift"), 0)),
            ("Test impact", "Observed uplift %", lambda r: pct(r.get("uplift_pct"))),
            (
                "Test impact",
                "Actual total (test period)",
                lambda r: num(
                    np.sum(r["y_test_actual"]) if r.get("y_test_actual") is not None else None, 0
                ),
            ),
            (
                "Test impact",
                "Expected without test",
                lambda r: num(
                    np.sum(r["y_pred_test"]) if r.get("y_pred_test") is not None else None, 0
                ),
            ),
            (
                "Test impact",
                "Percentile vs placebos",
                lambda r: pct(r.get("placebo_percentile_rank")),
            ),
            (
                "Test impact",
                "Placebo p-value (two-sided)",
                lambda r: p_value_text(r),
            ),
        ]
    ok_runs = [r for r in runs if r.ok]
    data = []
    for section, metric, getter in rows:
        row = {"Section": section, "Metric": metric}
        for run in ok_runs:
            try:
                row[run.label] = getter(run.result)
            except Exception:
                row[run.label] = "—"
        data.append(row)
    return pd.DataFrame(data)


def folds_table(res: dict, frequency: str) -> pd.DataFrame:
    folds = res.get("rolling_origin_folds")
    if folds is None or len(folds) == 0:
        return pd.DataFrame()
    cols = [
        c
        for c in [
            "fold_number",
            "training_periods",
            "forecast_horizon_periods",
            "test_start_date",
            "test_end_date",
            "smape",
            "bias_pct",
            "uplift_error_pct",
        ]
        if c in folds.columns
    ]
    out = folds[cols].copy()
    unit = "days" if frequency == "daily" else "weeks"
    return out.rename(
        columns={
            "fold_number": "Fold",
            "training_periods": f"Training {unit}",
            "forecast_horizon_periods": f"Horizon ({unit})",
            "test_start_date": "Forecast start",
            "test_end_date": "Forecast end",
            "smape": "sMAPE %",
            "bias_pct": "Bias %",
            "uplift_error_pct": "Uplift error %",
        }
    )


def xlsx_bytes(sheets: dict[str, pd.DataFrame | None]) -> bytes:
    """Write several DataFrames to one in-memory workbook (None sheets skipped)."""
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        wrote = False
        for name, frame in sheets.items():
            if frame is None or frame.empty:
                continue
            frame.to_excel(writer, sheet_name=name[:31], index=False)
            wrote = True
        if not wrote:
            pd.DataFrame({"Note": ["No data available."]}).to_excel(
                writer, sheet_name="Data", index=False
            )
    return buffer.getvalue()

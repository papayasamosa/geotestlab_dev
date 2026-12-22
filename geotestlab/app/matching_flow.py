"""Matching orchestration for the Design tab (pure; no Streamlit).

Wraps the Streamlit-free strategies in ``geotestlab.matching`` with the exact
run loop the original app used: fit one structural basis on the eligible
universe (test regions + control pool), score every candidate control-group
size in the chosen range, and keep the size with the lowest Weighted
Structural Distance.
"""

from __future__ import annotations

import io
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from geotestlab.matching import (
    ADOBE_COL,
    GUIDED_SEARCH_CONFIG,
    POPULATION_COL,
    MatchConstraints,
    basic_strategy,
    build_kpi_pattern_agg_df,
    build_kpi_pattern_wide_from_regional,
    calculate_metrics,
    find_guided_test_group,
    fit_structural_stats,
    impute_missing_features,
    index_kpi_series_to_100,
    intermediate_strategy,
    make_fast_metrics_fn,
    nearest_neighbor_start,
    preprocess_data,
    retain_kpi_dates,
    stochastic_genetic_search,
    validate_constraints,
)

STRATEGY_LABELS = {
    "basic": "Fast",
    "intermediate": "Balanced",
    "advanced": "Thorough",
}
STRATEGY_HELP = {
    "basic": "Nearest-neighbour: picks the controls closest to the test group. Seconds.",
    "intermediate": "Starts from the fast answer, then swaps controls while balance improves.",
    "advanced": "Random-swap search over many combinations. Slowest, most thorough.",
}
SETUP_LABELS = {
    "pick_test": "I pick test — find controls",
    "pick_both": "I pick both groups",
    "rules": "Build both from rules",
}

MAX_CONTROL_POOL = 50
MAX_HILL_CLIMBING_SWAPS = 15
DEFAULT_GENETIC_ITERATIONS = 1000
SMD_GOOD = 0.20
SMD_HIGH = 0.50


class MatchingError(ValueError):
    """A matching request that cannot be run as specified (shown to the user)."""


@dataclass
class Universe:
    """The regions available for matching, one row per region.

    ``agg_df`` has the geography column, ``POPULATION_COL`` (population in the
    demographic basis, total KPI volume in the KPI-history basis) and one
    column per matching feature.
    """

    agg_df: pd.DataFrame
    geo_col: str
    features: list[str]
    basis: str  # "demographics" | "kpi_history"
    size_label: str = "population"
    notes: list[str] = field(default_factory=list)

    @property
    def regions(self) -> list[str]:
        return sorted(self.agg_df[self.geo_col].dropna().astype(str).unique().tolist())

    @property
    def total_size(self) -> float:
        return float(self.agg_df[POPULATION_COL].sum())

    def share_map(self) -> dict[str, float]:
        total = self.total_size
        if total <= 0:
            return {r: 0.0 for r in self.regions}
        sizes = self.agg_df.groupby(self.geo_col)[POPULATION_COL].sum()
        return {str(r): float(v) / total * 100 for r, v in sizes.items()}

    def share(self, regions: Iterable[str]) -> float:
        shares = self.share_map()
        return float(sum(shares.get(str(r), 0.0) for r in regions))


@dataclass
class GroupMetrics:
    weighted_structural_distance: float
    mean_abs_smd: float
    features: list[str]
    smd: list[float]
    test_means: list[float]
    control_means: list[float]
    weights: list[float]
    weighted_contributions: list[float]
    test_share: float
    control_share: float

    def balance_table(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "Feature": self.features,
                "Weight": self.weights,
                "Test mean": self.test_means,
                "Control mean": self.control_means,
                "Abs SMD": self.smd,
                "Weighted contribution": self.weighted_contributions,
            }
        ).sort_values("Abs SMD", ascending=False, na_position="last")


@dataclass
class MatchOutcome:
    test_regions: list[str]
    control_regions: list[str]
    control_pool: list[str]
    size_curve: list[dict] = field(default_factory=list)
    convergence: list[float] = field(default_factory=list)
    achieved_share: float | None = None
    target_met: bool | None = None
    messages: list[str] = field(default_factory=list)


def balance_rating(mean_abs_smd: float | None) -> str:
    """'good' / 'moderate' / 'poor' / 'unknown' for a mean absolute SMD."""
    if mean_abs_smd is None or not np.isfinite(mean_abs_smd):
        return "unknown"
    if mean_abs_smd < SMD_GOOD:
        return "good"
    if mean_abs_smd < SMD_HIGH:
        return "moderate"
    return "poor"


def default_pool_range(pool_size: int) -> tuple[int, int]:
    """Default control-group size range: half the pool (min 2) up to the pool size."""
    upper = min(pool_size, MAX_CONTROL_POOL)
    lower = max(2, int(np.ceil(upper / 2)))
    return (min(lower, upper), upper)


# ---------------------------------------------------------------------------
# Universe builders
# ---------------------------------------------------------------------------
def build_kpi_history_universe(
    dataset,
    metric: str,
    dates: Sequence[pd.Timestamp],
    excluded_dates: Iterable[pd.Timestamp],
    region_col_label: str,
) -> Universe:
    """Build the KPI-history matching universe from the canonical KPI dataset.

    Each region's KPI series over ``dates`` (minus ``excluded_dates``) is
    indexed to its own mean = 100, so matching compares the *shape* of the
    series, not its volume. Regions with a gap in the retained window are
    dropped (they cannot be indexed) and reported in ``notes``.
    """
    dates = [pd.Timestamp(d) for d in dates]
    excluded = {pd.Timestamp(d) for d in excluded_dates}
    wide_full = build_kpi_pattern_wide_from_regional(dataset, str(metric), dates)
    retained = [d for d in dates if d not in excluded]
    if len(retained) < 2:
        raise MatchingError(
            "At least two dates are needed in the matching window after excluded dates are removed."
        )
    wide_raw, incomplete = retain_kpi_dates(wide_full, retained)
    if wide_raw.empty:
        raise MatchingError("No region has KPI data in the selected matching window.")
    indexed = index_kpi_series_to_100(wide_raw)
    features = [f"wk_{d.strftime('%Y%m%d')}" for d in retained]
    agg_df = build_kpi_pattern_agg_df(indexed, wide_raw, region_col_label, features)
    notes = []
    if incomplete:
        shown = ", ".join(incomplete[:10]) + ("…" if len(incomplete) > 10 else "")
        notes.append(
            f"{len(incomplete)} region(s) have a missing KPI value in the matching window and "
            f"were left out: {shown}"
        )
    return Universe(
        agg_df=agg_df,
        geo_col=region_col_label,
        features=features,
        basis="kpi_history",
        size_label="KPI volume",
        notes=notes,
    )


def feature_label(feature: str) -> str:
    """Readable label for a matching feature (KPI-history features are dates)."""
    if isinstance(feature, str) and feature.startswith("wk_"):
        try:
            return pd.to_datetime(feature[3:], format="%Y%m%d").strftime("%d %b %Y")
        except (ValueError, TypeError):
            return feature
    return feature


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------
def _subset(agg_df: pd.DataFrame, geo_col: str, regions: Iterable[str]) -> pd.DataFrame:
    wanted = {str(r) for r in regions}
    return agg_df[agg_df[geo_col].astype(str).isin(wanted)].copy()


def evaluate_groups(
    universe: Universe,
    test_regions: Sequence[str],
    control_regions: Sequence[str],
    weights: dict[str, float],
    control_pool: Sequence[str] | None = None,
) -> GroupMetrics:
    """Balance metrics for a given test/control split.

    The standardisation basis is fitted on the eligible universe (test regions
    plus the control pool the controls were chosen from; the controls
    themselves when no pool is known), exactly as the matching run does, so a
    design reloaded from file shows the same numbers it was saved with.
    """
    agg_df, geo_col, features = universe.agg_df, universe.geo_col, universe.features
    test_df = impute_missing_features(_subset(agg_df, geo_col, test_regions), features)
    control_df = _subset(agg_df, geo_col, control_regions)
    pool = list(control_pool) if control_pool else list(control_regions)
    pool_df = impute_missing_features(_subset(agg_df, geo_col, pool), features)
    eligible = impute_missing_features(pd.concat([test_df, pool_df], axis=0), features)
    means, stds = fit_structural_stats(eligible, features)
    w = {f: float(weights.get(f, 1.0)) for f in features}
    m = calculate_metrics(test_df, control_df, features, w, means.to_dict(), stds.to_dict())
    n = len(m["smd_list"])
    return GroupMetrics(
        weighted_structural_distance=float(m["weighted_structural_distance"]),
        mean_abs_smd=float(m["mean_abs_smd"]),
        features=list(features[:n]),
        smd=[float(x) if np.isfinite(x) else float("nan") for x in m["smd_list"]],
        test_means=[float(x) for x in list(m["test_means"])[:n]],
        control_means=[float(x) for x in list(m["control_means"])[:n]],
        weights=[w[f] for f in features[:n]],
        weighted_contributions=[float(x) for x in list(m["weighted_contributions"])[:n]],
        test_share=universe.share(test_regions),
        control_share=universe.share(control_regions),
    )


# ---------------------------------------------------------------------------
# Runs
# ---------------------------------------------------------------------------
ProgressFn = Callable[[int, int, int], None]


def run_auto_match(
    universe: Universe,
    test_regions: Sequence[str],
    pool_regions: Sequence[str],
    weights: dict[str, float],
    strategy: str,
    size_range: tuple[int, int] | None,
    one_to_one: bool = False,
    genetic_iterations: int = DEFAULT_GENETIC_ITERATIONS,
    progress: ProgressFn | None = None,
) -> MatchOutcome:
    """Find the best-balanced control group for fixed test regions."""
    agg_df, geo_col, features = universe.agg_df, universe.geo_col, universe.features
    test_regions = [str(r) for r in test_regions]
    pool_regions = [str(r) for r in pool_regions if str(r) not in set(test_regions)]
    if not test_regions:
        raise MatchingError("Choose at least one test region.")
    if not features:
        raise MatchingError("No numeric matching features were found for this geography.")
    if len(pool_regions) < 1:
        raise MatchingError("There are no regions left to use as controls.")

    if one_to_one:
        sizes = [len(test_regions)]
    else:
        if size_range is None:
            size_range = default_pool_range(len(pool_regions))
        lo, hi = int(size_range[0]), int(size_range[1])
        lo, hi = max(1, min(lo, hi)), max(lo, hi)
        sizes = list(range(lo, hi + 1))
    if max(sizes) > len(pool_regions):
        raise MatchingError(
            f"The control group size can't exceed the {len(pool_regions)} available control "
            f"region(s). Reduce the size range in Search settings."
        )

    test_df = impute_missing_features(_subset(agg_df, geo_col, test_regions), features)
    pool_df = impute_missing_features(_subset(agg_df, geo_col, pool_regions), features)
    eligible = impute_missing_features(pd.concat([test_df, pool_df], axis=0), features)
    means, stds = fit_structural_stats(eligible, features)
    means_t = tuple(float(means[f]) for f in features)
    stds_t = tuple(float(stds[f]) for f in features)
    w = {f: float(weights.get(f, 1.0)) for f in features}
    _, p_scaled, t_cent = preprocess_data(pool_df, test_df, features, w, means_t, stds_t)
    means_d, stds_d = dict(zip(features, means_t)), dict(zip(features, stds_t))
    fast_metrics = make_fast_metrics_fn(pool_df, test_df, features, w, means_d, stds_d)

    best_score, best_idx, best_conv = float("inf"), None, []
    size_curve = []
    for i, n in enumerate(sizes):
        conv: list[float] = []
        if strategy == "intermediate":
            idx, metrics, conv = intermediate_strategy(
                pool_df, p_scaled, t_cent, n, fast_metrics, MAX_HILL_CLIMBING_SWAPS
            )
        elif strategy == "advanced":
            start = nearest_neighbor_start(pool_df, p_scaled, t_cent, n)
            idx, metrics, _, conv = stochastic_genetic_search(
                pool_df,
                test_df,
                features,
                w,
                n,
                calculate_metrics,
                means_d,
                stds_d,
                nn_start_idx=start,
                n_iterations=int(genetic_iterations),
                random_state=42,
                fast_metrics_fn=fast_metrics,
            )
        else:
            idx, metrics = basic_strategy(pool_df, p_scaled, t_cent, n, fast_metrics)
        score = float(metrics["weighted_structural_distance"])
        size_curve.append(
            {
                "controls": n,
                "weighted_structural_distance": score,
                "mean_abs_smd": float(metrics["mean_abs_smd"]),
            }
        )
        if score < best_score:
            best_score, best_idx, best_conv = score, list(idx), list(conv)
        if progress is not None:
            progress(i + 1, len(sizes), n)

    controls = sorted(pool_df.loc[best_idx, geo_col].astype(str).tolist())
    return MatchOutcome(
        test_regions=sorted(test_regions),
        control_regions=controls,
        control_pool=sorted(pool_regions),
        size_curve=size_curve,
        convergence=[float(x) for x in best_conv],
    )


def run_rules_match(
    universe: Universe,
    constraints: MatchConstraints,
    target_share: float,
    tolerance: float,
    search_iterations: int,
    weights: dict[str, float],
    strategy: str,
    size_range: tuple[int, int] | None,
    one_to_one: bool = False,
    genetic_iterations: int = DEFAULT_GENETIC_ITERATIONS,
    progress: ProgressFn | None = None,
) -> MatchOutcome:
    """Build the test group from share targets and rules, then match controls."""
    conflicts = validate_constraints(constraints)
    if conflicts:
        lines = [f"{c.region} ({', '.join(c.fields)})" for c in conflicts]
        raise MatchingError(
            "A region is assigned to rules that contradict each other: " + "; ".join(lines)
        )
    agg_df, geo_col = universe.agg_df, universe.geo_col
    excluded_from_test = set(constraints.test_only_exclude) | set(constraints.exclude_from_both)
    excluded_from_control = set(constraints.control_only_exclude) | set(
        constraints.exclude_from_both
    )
    rng = np.random.default_rng(GUIDED_SEARCH_CONFIG.seed)
    test, share, met = find_guided_test_group(
        agg_df,
        geo_col,
        universe.total_size,
        list(constraints.force_test_include),
        sorted(excluded_from_test),
        list(constraints.force_control_include),
        sorted(excluded_from_control),
        target_share,
        tolerance,
        int(search_iterations),
        rng=rng,
    )
    if not test:
        raise MatchingError("No test group satisfies these rules. Loosen the rules and try again.")
    all_regions = set(universe.regions)
    pool = sorted(
        (all_regions - set(test) - excluded_from_control) | set(constraints.force_control_include)
    )
    messages = []
    if size_range is not None and not one_to_one:
        lo, hi = size_range
        if hi > len(pool):
            hi = len(pool)
            lo = min(lo, hi)
            messages.append(
                f"The control group size range was reduced to {lo}–{hi} because only "
                f"{len(pool)} regions remain after the test group was built."
            )
            size_range = (lo, hi)
    outcome = run_auto_match(
        universe,
        test,
        pool,
        weights,
        strategy,
        size_range,
        one_to_one=one_to_one,
        genetic_iterations=genetic_iterations,
        progress=progress,
    )
    outcome.achieved_share = float(share) * 100
    outcome.target_met = bool(met)
    outcome.messages = messages + outcome.messages
    if not met:
        outcome.messages.append(
            f"The target share wasn't reachable within ±{tolerance:g} points; the closest "
            f"test group covers {share * 100:.1f}% (target {target_share:g}%)."
        )
    return outcome


def manual_groups(test_regions: Sequence[str], control_regions: Sequence[str]) -> MatchOutcome:
    test = sorted({str(r) for r in test_regions})
    control = sorted({str(r) for r in control_regions})
    if not test:
        raise MatchingError("Choose at least one test region.")
    if not control:
        raise MatchingError("Choose at least one control region.")
    overlap = set(test) & set(control)
    if overlap:
        raise MatchingError("A region can't be in both groups: " + ", ".join(sorted(overlap)))
    return MatchOutcome(test_regions=test, control_regions=control, control_pool=control)


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------
def assignments_table(
    universe: Universe,
    test_regions: Sequence[str],
    control_regions: Sequence[str],
    market: str | None = None,
    market_raw: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """One row per region (per Adobe region in the demographic basis) with its group."""
    test, control = {str(r) for r in test_regions}, {str(r) for r in control_regions}
    geo_col = universe.geo_col

    def group(region: str) -> str:
        if region in test:
            return "Test"
        if region in control:
            return "Control"
        return ""

    if market_raw is not None and ADOBE_COL in market_raw.columns and geo_col in market_raw.columns:
        table = market_raw[[ADOBE_COL, geo_col]].dropna().astype(str).drop_duplicates()
        table = table.apply(lambda col: col.str.strip())
        table.insert(0, "Market", market or "")
        table["Group"] = table[geo_col].map(group)
        return table.sort_values([geo_col, ADOBE_COL]).reset_index(drop=True)
    table = pd.DataFrame({geo_col: universe.regions})
    table["Group"] = table[geo_col].map(group)
    return table


def assignments_xlsx(table: pd.DataFrame) -> bytes:
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        table.to_excel(writer, sheet_name="Geo assignments", index=False)
        ws = writer.sheets["Geo assignments"]
        for cells in ws.columns:
            width = max((len(str(c.value)) for c in cells if c.value is not None), default=10)
            ws.column_dimensions[cells[0].column_letter].width = min(width + 4, 60)
    return buffer.getvalue()

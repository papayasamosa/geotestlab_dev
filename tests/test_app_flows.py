"""Matching and analysis orchestration on the bundled sample data (no Streamlit UI)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from geotestlab.app.analysis_flow import (
    RunSettings,
    build_analysis_frame,
    comparison_table,
    compute_power_curve,
    find_mde,
    period_flags,
    region_lookup,
    run_methods,
    series_frame,
)
from geotestlab.app.matching_flow import (
    MatchingError,
    assignments_table,
    balance_rating,
    build_kpi_history_universe,
    evaluate_groups,
    manual_groups,
    run_auto_match,
    run_rules_match,
)
from geotestlab.matching import MatchConstraints

ROOT = Path(__file__).resolve().parents[1]
WORKBOOK = (
    ROOT / "data" / "Population Stats for Geo Tests - Master Sheet Only v2 (Standardised).xlsx"
)
SAMPLE = ROOT / "data" / "sample_kpi_uk_weekly.xlsx"
TEST = ["Border", "Tyne Tees"]
OUTAGE = pd.Timestamp("2024-08-12")


@pytest.fixture(scope="module")
def loaders():
    from geotestlab.app import loaders as module

    return module


@pytest.fixture(scope="module")
def universe(loaders):
    return loaders.demographic_universe("UK", "ITV Regions", str(WORKBOOK))


@pytest.fixture(scope="module")
def parsed(loaders):
    return loaders.parse_kpi(SAMPLE.read_bytes(), None, None)


@pytest.fixture(scope="module")
def frame(loaders, universe, parsed):
    lookup = region_lookup(loaders.market_sheet("UK", str(WORKBOOK)), "ITV Regions")
    return build_analysis_frame(parsed.data, "Sign-ups", universe.regions, lookup, [OUTAGE])


def test_auto_match_is_deterministic_and_reproducible_from_names(universe):
    pool = [r for r in universe.regions if r not in TEST]
    first = run_auto_match(universe, TEST, pool, {}, "basic", None)
    again = run_auto_match(universe, TEST, pool, {}, "basic", None)
    assert first.control_regions == again.control_regions
    assert not set(first.control_regions) & set(TEST)
    # Re-scoring the saved names (as when a design file is loaded) gives the run's own best score.
    metrics = evaluate_groups(
        universe, first.test_regions, first.control_regions, {}, first.control_pool
    )
    best = min(row["weighted_structural_distance"] for row in first.size_curve)
    assert metrics.weighted_structural_distance == pytest.approx(best, rel=1e-9)
    assert balance_rating(metrics.mean_abs_smd) in {"good", "moderate", "poor"}


@pytest.mark.parametrize("strategy", ["intermediate", "advanced"])
def test_slower_strategies_never_do_worse_than_fast(universe, strategy):
    pool = [r for r in universe.regions if r not in TEST]
    fast = run_auto_match(universe, TEST, pool, {}, "basic", (4, 6))
    other = run_auto_match(universe, TEST, pool, {}, strategy, (4, 6), genetic_iterations=200)
    best = lambda o: min(r["weighted_structural_distance"] for r in o.size_curve)  # noqa: E731
    assert best(other) <= best(fast) + 1e-12


def test_one_to_one_and_bad_sizes(universe):
    pool = [r for r in universe.regions if r not in TEST]
    outcome = run_auto_match(universe, TEST, pool, {}, "basic", None, one_to_one=True)
    assert len(outcome.control_regions) == len(TEST)
    with pytest.raises(MatchingError):
        run_auto_match(universe, TEST, pool, {}, "basic", (2, len(pool) + 5))
    with pytest.raises(MatchingError):
        run_auto_match(universe, [], pool, {}, "basic", None)


def test_rules_match_respects_rules(universe):
    constraints = MatchConstraints(
        exclude_from_both=("London",),
        force_test_include=("Border",),
        control_only_exclude=("Wales",),
    )
    outcome = run_rules_match(universe, constraints, 20, 5, 500, {}, "basic", None)
    assert "Border" in outcome.test_regions
    assert "London" not in outcome.test_regions + outcome.control_regions
    assert "Wales" not in outcome.control_regions
    assert outcome.achieved_share is not None
    conflicting = MatchConstraints(force_test_include=("Wales",), test_only_exclude=("Wales",))
    with pytest.raises(MatchingError, match="contradict"):
        run_rules_match(universe, conflicting, 20, 5, 500, {}, "basic", None)


def test_manual_groups_validation():
    assert manual_groups(["B", "A"], ["C"]).test_regions == ["A", "B"]
    with pytest.raises(MatchingError):
        manual_groups(["A"], ["A"])
    with pytest.raises(MatchingError):
        manual_groups(["A"], [])


def test_assignments_table_lists_every_adobe_region(loaders, universe):
    raw = loaders.market_sheet("UK", str(WORKBOOK))
    table = assignments_table(universe, TEST, ["Central"], "UK", raw)
    assert set(table["Group"]) == {"Test", "Control", ""}
    assert (table.loc[table["ITV Regions"] == "Border", "Group"] == "Test").all()
    assert len(table) == raw["Adobe Reference List"].dropna().nunique()


def test_kpi_mapping_and_outage_flags(parsed, frame, universe):
    flags = period_flags(parsed.data, "Sign-ups")
    assert [f.date for f in flags if f.auto_exclude] == [OUTAGE.date()]
    assert frame.unmapped_raw == []
    assert set(frame.covered) == set(universe.regions)
    assert OUTAGE not in set(frame.agg_df["date"])


def test_impact_recovers_the_planted_uplift(universe, frame):
    """The sample has +8% planted in Tyne Tees and Border over the last 8 weeks."""
    pool = [r for r in universe.regions if r not in TEST]
    controls = run_auto_match(universe, TEST, pool, {}, "basic", None).control_regions
    d = frame.dates
    settings = RunSettings("weekly", d[0], d[-9], d[-8], d[-1], False, None, None, 8, 13, False)
    runs = run_methods(frame.agg_df, TEST, controls, [], settings)
    assert [r.key for r in runs] == ["matched", "data_optimised"]
    for run in runs:
        assert run.ok, run.blockers
        assert 4.0 < run.result["uplift_pct"] < 12.0
    table = comparison_table(runs, include_impact=True)
    assert "Observed uplift %" in set(table["Metric"])
    series = series_frame(runs[0].result)
    assert set(series["Period"]) == {"Pre-period", "Test"}


def test_validation_mode_and_excluded_controls_method(universe, frame):
    d = frame.dates
    settings = RunSettings("weekly", d[0], d[-9], None, None, False, None, None, 4, 13, False)
    runs = run_methods(frame.agg_df, TEST, ["Central", "Granada", "Wales"], ["London"], settings)
    assert [r.key for r in runs] == ["matched", "data_optimised", "data_optimised_excl"]
    excl = runs[-1]
    assert "London" not in excl.controls_offered
    for run in runs:
        assert run.ok
        assert run.result["uplift"] is None  # no test period in design validation
        assert len(run.result["placebos"]) >= 5


def test_power_curve_and_mde():
    rng = np.random.default_rng(0)
    curve = compute_power_curve(rng.normal(0, 2, 40))
    assert curve["power_lift"].is_monotonic_increasing
    mde = find_mde(curve, "power_lift")
    assert mde is not None and 0 < mde < 15
    assert compute_power_curve([1, 2]).empty
    assert find_mde(compute_power_curve([1, 2]), "power_lift") is None


def test_p_value_never_shown_as_zero():
    from geotestlab.app.analysis_flow import p_value_text

    beat_all = {"placebo_p_value_two_sided": 0.0, "placebo_uplift_pcts": [1.0] * 40}
    assert p_value_text(beat_all) == "< 0.025"
    assert p_value_text({"placebo_p_value_two_sided": 0.06, "placebo_uplift_pcts": [1.0] * 40}) == (
        "0.060"
    )
    assert p_value_text({}) == "—"


def test_kpi_history_universe(parsed):
    dates = sorted(pd.to_datetime(parsed.regional_dataset.data["date"]).unique())[:40]
    uni = build_kpi_history_universe(parsed.regional_dataset, "Sign-ups", dates, [OUTAGE], "Region")
    assert uni.basis == "kpi_history"
    assert len(uni.features) == len([d for d in dates if d != OUTAGE])
    # Indexed to its own mean = 100 per region.
    assert np.allclose(uni.agg_df[uni.features].mean(axis=1), 100)
    with pytest.raises(MatchingError):
        build_kpi_history_universe(parsed.regional_dataset, "Sign-ups", dates[:1], [], "Region")

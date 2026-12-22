"""Session-state keys and the design <-> session mapping.

No Streamlit import: every function takes a ``MutableMapping`` — the app passes
``st.session_state``, tests pass a plain ``dict``.
"""

from __future__ import annotations

from collections.abc import MutableMapping
from datetime import UTC, datetime
from typing import Any

from geotestlab.app import APP_VERSION
from geotestlab.app.design_file import (
    build_design,
    iso_date,
    iso_range,
    parse_iso_date,
    parse_range,
)


class K:
    """Every session-state key the app uses (widget keys and stored results)."""

    # Sidebar — data
    KPI_FILE = "sb_kpi_file"
    KPI_REGION_COL = "sb_kpi_region_col"
    KPI_METRIC_COL = "sb_kpi_metric_col"
    METRIC = "sb_metric"
    FREQ = "sb_freq"
    FREQ_ACK = "sb_freq_ack"
    FREQ_FOR = "sb_freq_for"  # which file the frequency default was set for
    EXCLUDED = "sb_excluded"
    EXCLUDED_FOR = "sb_excluded_for"  # which (file, metric) the exclusions were set for
    # Sidebar — regions
    BASIS = "sb_basis"
    MARKET = "sb_market"
    GEO_LEVEL = "sb_geo_level"
    # Sidebar — design file
    DESIGN_UPLOAD = "sb_design_upload"
    DESIGN_NAME = "sb_design_name"
    DESIGN_NOTES = "sb_design_notes"
    LOADED_DESIGN = "loaded_design"

    # Design tab
    KP_WINDOW = "m_kp_window"
    SETUP = "m_setup"
    TEST = "m_test"
    CTRL = "m_ctrl"
    CTRL_EXCLUDE = "m_ctrl_exclude"
    RULE_SHARE = "m_rule_share"
    RULE_TOL = "m_rule_tol"
    RULE_ITERS = "m_rule_iters"
    RULE_EXCL_BOTH = "m_rule_excl_both"
    RULE_FORCE_TEST = "m_rule_force_test"
    RULE_NEVER_TEST = "m_rule_never_test"
    RULE_FORCE_CTRL = "m_rule_force_ctrl"
    RULE_NEVER_CTRL = "m_rule_never_ctrl"
    STRATEGY = "m_strategy"
    ONE_TO_ONE = "m_one_to_one"
    POOL_RANGE = "m_pool_range"
    GENETIC_ITERS = "m_genetic_iters"
    WEIGHTS = "weights"
    WEIGHTS_NONCE = "weights_nonce"
    MATCH = "match"
    MATCH_VIEW = "m_view"

    # Validate tab
    V_HISTORY = "v_history"
    V_WINDOW = "v_window"
    V_MIN_TRAIN = "v_min_train"
    V_LAG = "v_lag"
    V_CHART = "v_chart"
    V_POWER_DIR = "v_power_dir"
    VALIDATION = "validation"

    # Impact tab
    I_PRE = "i_pre"
    I_TEST = "i_test"
    I_USE_POST = "i_use_post"
    I_POST = "i_post"
    I_MIN_TRAIN = "i_min_train"
    I_LAG = "i_lag"
    I_CHART = "i_chart"
    I_INDEXED = "i_indexed"
    IMPACT = "impact"

    # Bayesian tab
    B_METHOD = "b_method"
    B_AR1 = "b_ar1"
    B_PRIORS = "b_priors"
    B_PROFILE = "b_profile"
    BAYES = "bayes"
    BAYES_TRACE = "bayes_trace"

    # Shell
    TABS = "main_tabs"
    FLASH = "flash"


EXCLUDED_FROM_DESIGN = "__from_design__"

SAMPLING_PROFILES = {
    "standard": {
        "label": "Standard (4 chains × 2,000 draws)",
        "draws": 2000,
        "tune": 1000,
        "chains": 4,
    },
    "quick": {
        "label": "Quick check (2 chains × 1,000 draws)",
        "draws": 1000,
        "tune": 1000,
        "chains": 2,
    },
}


def clear_results(
    state: MutableMapping,
    *,
    match: bool = False,
    validation: bool = True,
    impact: bool = True,
    bayes: bool = True,
) -> None:
    """Drop stored results that no longer correspond to the current inputs."""
    if match:
        state.pop(K.MATCH, None)
    if validation:
        state.pop(K.VALIDATION, None)
    if impact:
        state.pop(K.IMPACT, None)
    if bayes:
        state.pop(K.BAYES, None)
        state.pop(K.BAYES_TRACE, None)


def flash(state: MutableMapping, kind: str, message: str) -> None:
    """Queue a one-shot message shown at the top of the next run."""
    state.setdefault(K.FLASH, []).append((kind, message))


# ---------------------------------------------------------------------------
# Session -> design
# ---------------------------------------------------------------------------
def collect_design(
    state: MutableMapping,
    kpi_meta: dict | None = None,
    summary: dict | None = None,
    now: datetime | None = None,
) -> dict:
    """Build a design dict from the current session.

    ``kpi_meta`` describes the loaded KPI file (name, sha256, region/metric
    columns); ``summary`` carries headline balance metrics for the record.
    """
    kpi_meta = kpi_meta or {}
    match = state.get(K.MATCH) or {}
    use_post = bool(state.get(K.I_USE_POST, False))
    # Save the weights the groups were actually built with, so reloading the
    # design scores the same groups identically; unapplied edits in the weights
    # editor only count when there are no groups yet.
    source_weights = match.get("weights") if match else state.get(K.WEIGHTS)
    weights = {f: float(w) for f, w in (source_weights or {}).items() if float(w) != 1.0}
    stamp = (now or datetime.now(UTC)).replace(microsecond=0).isoformat()
    return build_design(
        name=str(state.get(K.DESIGN_NAME) or ""),
        notes=str(state.get(K.DESIGN_NOTES) or ""),
        saved_at=stamp,
        app_version=APP_VERSION,
        data={
            "kpi_file_name": kpi_meta.get("name"),
            "kpi_file_sha256": kpi_meta.get("sha256"),
            "kpi_region_column": kpi_meta.get("region_column"),
            "kpi_metric_column": kpi_meta.get("metric_column"),
            "kpi_metric": state.get(K.METRIC),
            "frequency": state.get(K.FREQ),
            "excluded_dates": [d for d in (iso_date(v) for v in state.get(K.EXCLUDED) or []) if d],
        },
        regions={
            "basis": match.get("basis") or state.get(K.BASIS) or "demographics",
            "market": match.get("market") or state.get(K.MARKET),
            "geography_level": match.get("geo_level") or state.get(K.GEO_LEVEL),
            "kpi_window": match.get("kpi_window") or iso_range(state.get(K.KP_WINDOW)),
        },
        matching={
            "setup_mode": match.get("setup_mode") or state.get(K.SETUP) or "pick_test",
            "strategy": match.get("strategy") or state.get(K.STRATEGY) or "basic",
            "test_regions": list(match.get("test_regions") or []),
            "control_regions": list(match.get("control_regions") or []),
            "control_pool": list(match.get("control_pool") or []),
            # The effective control-side exclusions the groups were built with.
            "excluded_from_controls": list(
                match.get("excluded_controls") if match else (state.get(K.CTRL_EXCLUDE) or [])
            ),
            "rules": {
                "target_share": state.get(K.RULE_SHARE, 25),
                "tolerance": state.get(K.RULE_TOL, 5),
                "exclude_from_both": list(state.get(K.RULE_EXCL_BOTH) or []),
                "force_test": list(state.get(K.RULE_FORCE_TEST) or []),
                "never_test": list(state.get(K.RULE_NEVER_TEST) or []),
                "force_control": list(state.get(K.RULE_FORCE_CTRL) or []),
                "never_control": list(state.get(K.RULE_NEVER_CTRL) or []),
                "search_iterations": state.get(K.RULE_ITERS, 2000),
            },
            "one_to_one": bool(state.get(K.ONE_TO_ONE, False)),
            "pool_size": list(state[K.POOL_RANGE]) if state.get(K.POOL_RANGE) else None,
            "search_iterations": state.get(K.GENETIC_ITERS, 1000),
            "weights": weights,
            "summary": summary or {},
        },
        validation={
            "history": iso_range(state.get(K.V_HISTORY)),
            "window_periods": state.get(K.V_WINDOW),
            "min_training_periods": state.get(K.V_MIN_TRAIN),
            "lagged_controls": bool(state.get(K.V_LAG, False)),
        },
        impact={
            "pre": iso_range(state.get(K.I_PRE)),
            "test": iso_range(state.get(K.I_TEST)),
            "post": iso_range(state.get(K.I_POST)) if use_post else None,
            "min_training_periods": state.get(K.I_MIN_TRAIN),
            "lagged_controls": bool(state.get(K.I_LAG, False)),
        },
        bayesian={
            "method": state.get(K.B_METHOD) or "matched",
            "ar1": bool(state.get(K.B_AR1, True)),
            "structural_priors": bool(state.get(K.B_PRIORS, False)),
            "profile": state.get(K.B_PROFILE) or "standard",
        },
    )


# ---------------------------------------------------------------------------
# Design -> session
# ---------------------------------------------------------------------------
def _set(state: MutableMapping, key: str, value: Any) -> None:
    """Set a key, or remove it when the design leaves the value unset."""
    if value is None:
        state.pop(key, None)
    else:
        state[key] = value


def apply_design(state: MutableMapping, design: dict) -> None:
    """Restore every setting and the chosen groups from a parsed design.

    Values that turn out not to fit the data loaded later (an unknown market,
    region or date) are reconciled — and reported — by the screens that use
    them. Stored results are cleared because they belong to the old inputs.
    """
    data, regions = design["data"], design["regions"]
    matching, rules = design["matching"], design["matching"]["rules"]
    validation, impact, bayes = design["validation"], design["impact"], design["bayesian"]

    clear_results(state, match=True)

    _set(state, K.BASIS, regions["basis"])
    _set(state, K.MARKET, regions.get("market"))
    _set(state, K.GEO_LEVEL, regions.get("geography_level"))
    _set(state, K.KP_WINDOW, parse_range(regions.get("kpi_window")))

    _set(state, K.KPI_REGION_COL, data.get("kpi_region_column"))
    _set(state, K.KPI_METRIC_COL, data.get("kpi_metric_column"))
    _set(state, K.METRIC, data.get("kpi_metric"))
    _set(state, K.FREQ, data.get("frequency"))
    state[K.FREQ_FOR] = EXCLUDED_FROM_DESIGN if data.get("frequency") else None
    state[K.EXCLUDED] = [d for d in (parse_iso_date(v) for v in data["excluded_dates"]) if d]
    state[K.EXCLUDED_FOR] = EXCLUDED_FROM_DESIGN

    state[K.SETUP] = matching["setup_mode"]
    state[K.STRATEGY] = matching["strategy"]
    state[K.TEST] = list(matching["test_regions"])
    state[K.CTRL] = list(matching["control_regions"])
    # ``excluded_from_controls`` is the effective list the groups were built with
    # (pick-test exclusions, or the rules' never-control + exclude-from-both).
    excluded_controls = sorted(set(matching["excluded_from_controls"]))
    state[K.CTRL_EXCLUDE] = excluded_controls if matching["setup_mode"] == "pick_test" else []
    state[K.RULE_SHARE] = int(rules.get("target_share") or 25)
    state[K.RULE_TOL] = int(rules.get("tolerance") or 5)
    state[K.RULE_ITERS] = int(rules.get("search_iterations") or 2000)
    state[K.RULE_EXCL_BOTH] = list(rules["exclude_from_both"])
    state[K.RULE_FORCE_TEST] = list(rules["force_test"])
    state[K.RULE_NEVER_TEST] = list(rules["never_test"])
    state[K.RULE_FORCE_CTRL] = list(rules["force_control"])
    state[K.RULE_NEVER_CTRL] = list(rules["never_control"])
    state[K.ONE_TO_ONE] = bool(matching.get("one_to_one"))
    _set(state, K.POOL_RANGE, tuple(matching["pool_size"]) if matching.get("pool_size") else None)
    state[K.GENETIC_ITERS] = int(matching.get("search_iterations") or 1000)
    state[K.WEIGHTS] = dict(matching.get("weights") or {})
    state[K.WEIGHTS_NONCE] = int(state.get(K.WEIGHTS_NONCE, 0)) + 1

    if matching["test_regions"] and matching["control_regions"]:
        state[K.MATCH] = {
            "basis": regions["basis"],
            "market": regions.get("market"),
            "geo_level": regions.get("geography_level"),
            "kpi_window": regions.get("kpi_window"),
            "setup_mode": matching["setup_mode"],
            "strategy": matching["strategy"],
            "test_regions": list(matching["test_regions"]),
            "control_regions": list(matching["control_regions"]),
            "control_pool": list(matching["control_pool"] or matching["control_regions"]),
            "excluded_controls": excluded_controls,
            "weights": dict(matching.get("weights") or {}),
            "size_curve": [],
            "convergence": [],
            "messages": [],
            "source": "file",
        }

    _set(state, K.V_HISTORY, parse_range(validation.get("history")))
    _set(state, K.V_WINDOW, validation.get("window_periods"))
    _set(state, K.V_MIN_TRAIN, validation.get("min_training_periods"))
    state[K.V_LAG] = bool(validation.get("lagged_controls"))

    _set(state, K.I_PRE, parse_range(impact.get("pre")))
    _set(state, K.I_TEST, parse_range(impact.get("test")))
    state[K.I_USE_POST] = impact.get("post") is not None
    _set(state, K.I_POST, parse_range(impact.get("post")))
    _set(state, K.I_MIN_TRAIN, impact.get("min_training_periods"))
    state[K.I_LAG] = bool(impact.get("lagged_controls"))

    state[K.B_METHOD] = bayes["method"]
    state[K.B_AR1] = bool(bayes.get("ar1", True))
    state[K.B_PRIORS] = bool(bayes.get("structural_priors", False))
    state[K.B_PROFILE] = bayes["profile"]

    _set(state, K.DESIGN_NAME, design.get("name") or None)
    _set(state, K.DESIGN_NOTES, design.get("notes") or None)
    state[K.LOADED_DESIGN] = design

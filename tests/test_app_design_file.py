"""Design file: build, serialise, parse, and the session round trip."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime

import pytest

from geotestlab.app.design_file import (
    SCHEMA,
    SCHEMA_VERSION,
    DesignFileError,
    build_design,
    design_filename,
    design_to_json,
    parse_design,
)
from geotestlab.app.state import EXCLUDED_FROM_DESIGN, K, apply_design, collect_design


def _session() -> dict:
    return {
        K.BASIS: "demographics",
        K.MARKET: "UK",
        K.GEO_LEVEL: "ITV Regions",
        K.METRIC: "Sign-ups",
        K.FREQ: "weekly",
        K.EXCLUDED: [date(2024, 8, 12)],
        K.SETUP: "pick_test",
        K.STRATEGY: "intermediate",
        K.CTRL_EXCLUDE: ["London"],
        K.WEIGHTS: {"Age 65+": 3.0, "Gender - Male": 1.0},
        K.MATCH: {
            "basis": "demographics",
            "market": "UK",
            "geo_level": "ITV Regions",
            "setup_mode": "pick_test",
            "strategy": "intermediate",
            "test_regions": ["Border", "Tyne Tees"],
            "control_regions": ["Central", "Granada"],
            "control_pool": ["Central", "Granada", "Wales"],
            "excluded_controls": ["London"],
            "weights": {"Age 65+": 3.0},
        },
        K.V_HISTORY: (date(2024, 1, 1), date(2025, 10, 27)),
        K.V_WINDOW: 8,
        K.V_MIN_TRAIN: 13,
        K.V_LAG: True,
        K.I_PRE: (date(2024, 1, 1), date(2025, 10, 27)),
        K.I_TEST: (date(2025, 11, 3), date(2025, 12, 22)),
        K.I_USE_POST: False,
        K.I_POST: (date(2025, 12, 29), date(2026, 1, 5)),
        K.B_METHOD: "data_optimised",
        K.B_AR1: False,
        K.B_PROFILE: "quick",
        K.DESIGN_NAME: "North TV test",
        K.DESIGN_NOTES: "Owner: growth team",
        # Results that must never end up in a design file.
        K.VALIDATION: {"runs": []},
    }


def test_round_trip_restores_groups_and_every_setting():
    design = collect_design(_session(), {"name": "kpi.xlsx", "sha256": "abc123"})
    restored: dict = {K.VALIDATION: {"runs": ["stale"]}, K.IMPACT: {"runs": []}}
    apply_design(restored, parse_design(design_to_json(design).encode("utf-8")))

    assert restored[K.MATCH]["test_regions"] == ["Border", "Tyne Tees"]
    assert restored[K.MATCH]["control_regions"] == ["Central", "Granada"]
    assert restored[K.MATCH]["control_pool"] == ["Central", "Granada", "Wales"]
    assert restored[K.MATCH]["excluded_controls"] == ["London"]
    assert restored[K.MATCH]["weights"] == {"Age 65+": 3.0}
    assert restored[K.MATCH]["source"] == "file"
    assert restored[K.TEST] == ["Border", "Tyne Tees"]
    assert restored[K.CTRL_EXCLUDE] == ["London"]
    assert restored[K.WEIGHTS] == {"Age 65+": 3.0}
    assert (restored[K.BASIS], restored[K.MARKET], restored[K.GEO_LEVEL]) == (
        "demographics",
        "UK",
        "ITV Regions",
    )
    assert restored[K.METRIC] == "Sign-ups"
    assert restored[K.EXCLUDED] == [date(2024, 8, 12)]
    assert restored[K.EXCLUDED_FOR] == EXCLUDED_FROM_DESIGN
    assert restored[K.V_HISTORY] == (date(2024, 1, 1), date(2025, 10, 27))
    assert (restored[K.V_WINDOW], restored[K.V_MIN_TRAIN], restored[K.V_LAG]) == (8, 13, True)
    assert restored[K.I_TEST] == (date(2025, 11, 3), date(2025, 12, 22))
    assert restored[K.I_USE_POST] is False and K.I_POST not in restored
    assert (restored[K.B_METHOD], restored[K.B_AR1], restored[K.B_PROFILE]) == (
        "data_optimised",
        False,
        "quick",
    )
    assert restored[K.DESIGN_NAME] == "North TV test"
    # Old results belong to the old inputs and are cleared.
    assert K.VALIDATION not in restored and K.IMPACT not in restored


def test_design_never_contains_results_or_kpi_data():
    design = collect_design(_session(), {"name": "kpi.xlsx", "sha256": "abc123"})
    text = design_to_json(design)
    assert "runs" not in text
    assert design["data"]["kpi_file_sha256"] == "abc123"
    assert set(design) == {
        "schema",
        "schema_version",
        "name",
        "notes",
        "saved_at",
        "app_version",
        "data",
        "regions",
        "matching",
        "validation",
        "impact",
        "bayesian",
    }


def test_only_non_default_weights_are_saved():
    design = collect_design(_session())
    assert design["matching"]["weights"] == {"Age 65+": 3.0}


def test_saved_weights_are_the_ones_the_groups_were_built_with():
    # Weights edited after matching (without re-running the search) must not be
    # saved with the old groups, or reloading would score them differently.
    session = _session()
    session[K.WEIGHTS] = {"Age 65+": 5.0, "Income": 2.0}
    design = collect_design(session)
    assert design["matching"]["weights"] == {"Age 65+": 3.0}

    restored: dict = {}
    apply_design(restored, parse_design(design_to_json(design)))
    assert restored[K.MATCH]["weights"] == {"Age 65+": 3.0}

    # With no groups yet, the editor's weights are the design's settings.
    session.pop(K.MATCH)
    assert collect_design(session)["matching"]["weights"] == {"Age 65+": 5.0, "Income": 2.0}


@pytest.mark.parametrize(
    "payload, message",
    [
        (b"not json", "isn't valid JSON"),
        (json.dumps({"hello": 1}).encode(), "isn't a GeoTestLab design"),
        (
            json.dumps({"schema": SCHEMA, "schema_version": SCHEMA_VERSION + 1}).encode(),
            "newer version",
        ),
        (
            json.dumps(
                {"schema": SCHEMA, "schema_version": 1, "regions": {"basis": "astrology"}}
            ).encode(),
            "Unknown matching basis",
        ),
        (
            json.dumps(
                {
                    "schema": SCHEMA,
                    "schema_version": 1,
                    "matching": {"test_regions": ["A"], "control_regions": ["A"]},
                }
            ).encode(),
            "both groups",
        ),
    ],
)
def test_bad_files_are_rejected_with_a_readable_message(payload, message):
    with pytest.raises(DesignFileError, match=message):
        parse_design(payload)


def test_parse_fills_defaults_and_drops_bad_values():
    minimal = {
        "schema": SCHEMA,
        "schema_version": 1,
        "matching": {
            "strategy": "warp-speed",
            "test_regions": ["A", None, ""],
            "weights": {"x": "2", "y": "heavy"},
            "pool_size": [3, "9"],
        },
        "impact": {"test": ["2025-12-22", "2025-11-03"]},
        "bayesian": {"profile": "turbo"},
    }
    design = parse_design(json.dumps(minimal))
    assert design["matching"]["strategy"] == "basic"
    assert design["matching"]["test_regions"] == ["A"]
    assert design["matching"]["weights"] == {"x": 2.0}
    assert design["matching"]["pool_size"] is None
    assert design["impact"]["test"] == ["2025-11-03", "2025-12-22"]  # reordered
    assert design["bayesian"]["profile"] == "standard"
    assert design["validation"]["history"] is None


def test_design_without_groups_restores_settings_only():
    design = build_design(regions={"basis": "kpi_history"})
    state: dict = {}
    apply_design(state, parse_design(design_to_json(design)))
    assert state[K.BASIS] == "kpi_history"
    assert K.MATCH not in state


def test_filename_is_safe():
    now = datetime(2026, 1, 2, 3, 4, tzinfo=UTC)
    assert design_filename("Q3 TV test – North/East!", now) == (
        "geotest-design_q3-tv-test-north-east_20260102-0304.json"
    )
    assert design_filename("", now) == "geotest-design_untitled_20260102-0304.json"

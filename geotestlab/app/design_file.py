"""Save and load a geo-test design as a small JSON file.

A design file captures every choice an analyst makes in the app — the region
universe, the test and control groups, and the settings used to validate and
measure the test — so the same design can be restored later by uploading the
KPI data again and then loading the file. It never contains KPI observations:
only names, dates and settings, plus a fingerprint of the KPI file it was
built with so the app can warn when different data is loaded.

Pure module: no Streamlit import.
"""

from __future__ import annotations

import json
import re
from copy import deepcopy
from datetime import UTC, date, datetime
from typing import Any

SCHEMA = "geotestlab-design"
SCHEMA_VERSION = 1

BASES = ("demographics", "kpi_history")
SETUP_MODES = ("pick_test", "pick_both", "rules")
STRATEGIES = ("basic", "intermediate", "advanced")
FREQUENCIES = ("weekly", "daily")
BAYES_METHODS = ("matched", "data_optimised", "data_optimised_excl")
BAYES_PROFILES = ("standard", "quick")


class DesignFileError(ValueError):
    """Raised when an uploaded design file cannot be used."""


def iso_date(value: Any) -> str | None:
    """Return ``YYYY-MM-DD`` for a date-like value, or ``None``."""
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        return value.date().isoformat()
    if isinstance(value, date):
        return value.isoformat()
    try:
        import pandas as pd

        ts = pd.Timestamp(value)
        if pd.isna(ts):
            return None
        return ts.date().isoformat()
    except Exception:
        return None


def parse_iso_date(value: Any) -> date | None:
    """Parse a ``YYYY-MM-DD`` string (or date-like) into a ``date``."""
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    try:
        return date.fromisoformat(str(value)[:10])
    except ValueError:
        return None


def iso_range(value: Any) -> list[str] | None:
    """Serialise a (start, end) pair as two ISO dates, or ``None``."""
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        return None
    start, end = iso_date(value[0]), iso_date(value[1])
    if start is None or end is None:
        return None
    return [start, end]


def parse_range(value: Any) -> tuple[date, date] | None:
    if not value or not isinstance(value, (list, tuple)) or len(value) != 2:
        return None
    start, end = parse_iso_date(value[0]), parse_iso_date(value[1])
    if start is None or end is None:
        return None
    return (start, end) if start <= end else (end, start)


def empty_design() -> dict:
    """The full design structure with every optional value unset."""
    return {
        "schema": SCHEMA,
        "schema_version": SCHEMA_VERSION,
        "name": "",
        "notes": "",
        "saved_at": None,
        "app_version": None,
        "data": {
            "kpi_file_name": None,
            "kpi_file_sha256": None,
            "kpi_region_column": None,
            "kpi_metric_column": None,
            "kpi_metric": None,
            "frequency": None,
            "excluded_dates": [],
        },
        "regions": {
            "basis": "demographics",
            "market": None,
            "geography_level": None,
            "kpi_window": None,
        },
        "matching": {
            "setup_mode": "pick_test",
            "strategy": "basic",
            "test_regions": [],
            "control_regions": [],
            "control_pool": [],
            "excluded_from_controls": [],
            "rules": {
                "target_share": 25,
                "tolerance": 5,
                "exclude_from_both": [],
                "force_test": [],
                "never_test": [],
                "force_control": [],
                "never_control": [],
                "search_iterations": 2000,
            },
            "one_to_one": False,
            "pool_size": None,
            "search_iterations": 1000,
            "weights": {},
            "summary": {},
        },
        "validation": {
            "history": None,
            "window_periods": None,
            "min_training_periods": None,
            "lagged_controls": False,
        },
        "impact": {
            "pre": None,
            "test": None,
            "post": None,
            "min_training_periods": None,
            "lagged_controls": False,
        },
        "bayesian": {
            "method": "matched",
            "ar1": True,
            "structural_priors": False,
            "profile": "standard",
        },
    }


def _merge(base: dict, override: dict) -> dict:
    out = deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


def _str_list(value: Any, field: str) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, (list, tuple)):
        raise DesignFileError(f"'{field}' must be a list of region names.")
    return [str(v) for v in value if v is not None and str(v).strip() != ""]


def build_design(**sections: Any) -> dict:
    """Assemble a design dict from section overrides (missing sections default).

    ``saved_at`` is stamped now (UTC) unless supplied.
    """
    design = _merge(empty_design(), sections)
    design["schema"] = SCHEMA
    design["schema_version"] = SCHEMA_VERSION
    if not design.get("saved_at"):
        design["saved_at"] = datetime.now(UTC).replace(microsecond=0).isoformat()
    return design


def design_to_json(design: dict) -> str:
    return json.dumps(design, indent=2, ensure_ascii=False, default=str)


def parse_design(raw: bytes | str) -> dict:
    """Parse and validate an uploaded design file.

    Returns a normalised design dict: every section present, region lists as
    ``list[str]``, dates as ISO strings, unknown enum values replaced by the
    defaults. Raises :class:`DesignFileError` with a readable message when the
    file is not a GeoTestLab design.
    """
    try:
        text = raw.decode("utf-8-sig") if isinstance(raw, bytes) else raw
        payload = json.loads(text)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise DesignFileError(
            "This file isn't valid JSON. Choose a design file saved from GeoTestLab (.json)."
        ) from exc
    if not isinstance(payload, dict) or payload.get("schema") != SCHEMA:
        raise DesignFileError(
            "This JSON file isn't a GeoTestLab design. Choose a file saved with "
            "'Download design file'."
        )
    version = payload.get("schema_version")
    if not isinstance(version, int) or version < 1:
        raise DesignFileError("The design file has no valid schema version.")
    if version > SCHEMA_VERSION:
        raise DesignFileError(
            f"This design was saved by a newer version of GeoTestLab (format v{version}); "
            f"this app reads up to v{SCHEMA_VERSION}. Update the app and try again."
        )

    design = _merge(empty_design(), payload)

    data = design["data"]
    data["excluded_dates"] = [
        d for d in (iso_date(v) for v in data.get("excluded_dates") or []) if d
    ]
    if data.get("frequency") not in FREQUENCIES:
        data["frequency"] = None

    regions = design["regions"]
    if regions.get("basis") not in BASES:
        raise DesignFileError(
            f"Unknown matching basis {regions.get('basis')!r} in the design file."
        )
    regions["kpi_window"] = iso_range(parse_range(regions.get("kpi_window")))

    matching = design["matching"]
    if matching.get("setup_mode") not in SETUP_MODES:
        matching["setup_mode"] = "pick_test"
    if matching.get("strategy") not in STRATEGIES:
        matching["strategy"] = "basic"
    for field in ("test_regions", "control_regions", "control_pool", "excluded_from_controls"):
        matching[field] = _str_list(matching.get(field), f"matching.{field}")
    rules = matching["rules"]
    for field in (
        "exclude_from_both",
        "force_test",
        "never_test",
        "force_control",
        "never_control",
    ):
        rules[field] = _str_list(rules.get(field), f"matching.rules.{field}")
    overlap = set(matching["test_regions"]) & set(matching["control_regions"])
    if overlap:
        raise DesignFileError(
            "The design file lists the same region in both groups: " + ", ".join(sorted(overlap))
        )
    weights = matching.get("weights") or {}
    if not isinstance(weights, dict):
        weights = {}
    clean_weights = {}
    for feature, weight in weights.items():
        try:
            clean_weights[str(feature)] = float(weight)
        except (TypeError, ValueError):
            continue
    matching["weights"] = clean_weights
    pool_size = matching.get("pool_size")
    if not (
        isinstance(pool_size, (list, tuple))
        and len(pool_size) == 2
        and all(isinstance(v, int) for v in pool_size)
    ):
        matching["pool_size"] = None

    validation = design["validation"]
    validation["history"] = iso_range(parse_range(validation.get("history")))
    impact = design["impact"]
    for field in ("pre", "test", "post"):
        impact[field] = iso_range(parse_range(impact.get(field)))

    bayesian = design["bayesian"]
    if bayesian.get("method") not in BAYES_METHODS:
        bayesian["method"] = "matched"
    if bayesian.get("profile") not in BAYES_PROFILES:
        bayesian["profile"] = "standard"
    return design


def design_filename(name: str, now: datetime | None = None) -> str:
    """A safe, descriptive download filename for a design."""
    stamp = (now or datetime.now(UTC)).strftime("%Y%m%d-%H%M")
    slug = re.sub(r"[^A-Za-z0-9]+", "-", (name or "").strip()).strip("-").lower()[:60]
    return f"geotest-design_{slug or 'untitled'}_{stamp}.json"

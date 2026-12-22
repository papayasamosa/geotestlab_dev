"""Cached data loaders (Streamlit ``cache_data`` wrappers).

Streamlit reruns the whole script on every interaction, so anything derived
from a file is cached on the file's identity (path + sheet, or the uploaded
bytes / their SHA-256) and the user's selections.
"""

from __future__ import annotations

import hashlib
import os
import unicodedata
from pathlib import Path

import pandas as pd
import streamlit as st

from geotestlab.app.analysis_flow import AnalysisFrame, build_analysis_frame, region_lookup
from geotestlab.app.matching_flow import Universe, build_kpi_history_universe
from geotestlab.data.ingestion import (
    detect_date_columns,
    detect_metric_column,
    load_and_reshape_kpi,
)
from geotestlab.data.models import ParsedKPIData
from geotestlab.matching import (
    POPULATION_COL,
    aggregate_market_data,
    get_grouping_columns,
    get_numeric_metric_columns,
    impute_missing_features,
    normalise_column_names,
    prepare_market_dataframe,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = os.environ.get(
    "GEOTESTLAB_DATA_PATH",
    str(
        REPO_ROOT
        / "data"
        / "Population Stats for Geo Tests - Master Sheet Only v2 (Standardised).xlsx"
    ),
)
SAMPLE_KPI_PATH = REPO_ROOT / "data" / "sample_kpi_uk_weekly.xlsx"
EXCEL_ERRORS = ["#N/A", "#DIV/0!", "#VALUE!", "#REF!", "#NAME?", "#NUM!", "#NULL!"]


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _repair_text(value):
    if not isinstance(value, str):
        return value
    text = value.strip()
    try:
        text = text.encode("latin1").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        pass
    return unicodedata.normalize("NFC", text.replace("--", "–"))


# ---------------------------------------------------------------------------
# Bundled population workbook
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def workbook_markets(path: str = DATA_PATH) -> list[str]:
    return list(pd.ExcelFile(path, engine="calamine").sheet_names)


@st.cache_data(show_spinner=False)
def market_sheet(market: str, path: str = DATA_PATH) -> pd.DataFrame:
    """The raw market sheet (one row per Adobe region), cleaned."""
    try:
        df = pd.read_excel(path, sheet_name=market, engine="calamine", dtype=str)
    except Exception:
        df = pd.read_excel(path, sheet_name=market, engine="openpyxl", dtype=str)
    df = normalise_column_names(df).replace(EXCEL_ERRORS, pd.NA)
    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].map(_repair_text)
    df = df.dropna(axis=1, how="all").dropna(axis=0, how="all")
    df["Market"] = market
    return df


@st.cache_data(show_spinner=False)
def geography_levels(market: str, path: str = DATA_PATH) -> list[str]:
    return get_grouping_columns(prepare_market_dataframe(market_sheet(market, path)))


@st.cache_data(show_spinner=False)
def demographic_universe(market: str, geo_level: str, path: str = DATA_PATH) -> Universe:
    market_df = prepare_market_dataframe(market_sheet(market, path))
    grouping = get_grouping_columns(market_df)
    features = get_numeric_metric_columns(market_df, grouping)
    agg = aggregate_market_data(market_df, geo_level, features, population_col=POPULATION_COL)
    agg = impute_missing_features(agg, features)
    agg = agg.dropna(subset=[geo_level, POPULATION_COL])
    agg = agg[agg[POPULATION_COL] > 0].reset_index(drop=True)
    agg[geo_level] = agg[geo_level].astype(str)
    return Universe(
        agg_df=agg,
        geo_col=geo_level,
        features=list(features),
        basis="demographics",
        size_label="population",
    )


# ---------------------------------------------------------------------------
# Uploaded KPI file
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False, max_entries=8)
def kpi_columns(file_bytes: bytes) -> dict:
    """Peek at the header: identifier columns, date-column count, default metric column."""
    import io

    bio = io.BytesIO(file_bytes)
    try:
        head = pd.read_excel(bio, engine="calamine", header=0, nrows=5)
    except Exception:
        bio.seek(0)
        head = pd.read_excel(bio, engine="openpyxl", header=0, nrows=5)
    date_cols = detect_date_columns(head)
    id_cols = [str(c) for c in head.columns if c not in date_cols]
    return {
        "id_columns": id_cols,
        "n_dates": len(date_cols),
        "metric_column": detect_metric_column(id_cols),
    }


@st.cache_data(show_spinner=False, max_entries=8)
def parse_kpi(file_bytes: bytes, region_col: str | None, metric_col: str | None) -> ParsedKPIData:
    import io

    return load_and_reshape_kpi(io.BytesIO(file_bytes), agg_col=region_col, metric_col=metric_col)


@st.cache_data(show_spinner=False, max_entries=16)
def kpi_history_universe(
    kpi_sha: str,
    region_col: str | None,
    metric_col: str | None,
    _dataset,
    metric: str,
    window: tuple[str, str],
    excluded: tuple[str, ...],
    region_label: str,
) -> Universe:
    metric_rows = _dataset.data[_dataset.data["metric"].astype(str) == str(metric)]
    start, end = pd.Timestamp(window[0]), pd.Timestamp(window[1])
    dates = [
        pd.Timestamp(d)
        for d in sorted(pd.to_datetime(metric_rows["date"]).unique())
        if start <= pd.Timestamp(d) <= end
    ]
    return build_kpi_history_universe(
        _dataset, metric, dates, [pd.Timestamp(d) for d in excluded], region_label
    )


@st.cache_data(show_spinner=False, max_entries=16)
def analysis_frame(
    kpi_sha: str,
    region_col: str | None,
    metric_col: str | None,
    _long_df: pd.DataFrame,
    metric: str,
    basis: str,
    market: str | None,
    geo_level: str | None,
    excluded: tuple[str, ...],
) -> AnalysisFrame:
    """KPI series mapped onto the matching geography (cached per file + selections)."""
    if basis == "demographics":
        universe = demographic_universe(market, geo_level)
        lookup = region_lookup(market_sheet(market), geo_level)
        valid = universe.regions
    else:
        lookup = {}
        valid = sorted(_long_df["region_raw"].astype(str).str.strip().unique().tolist())
    return build_analysis_frame(_long_df, metric, valid, lookup, excluded)

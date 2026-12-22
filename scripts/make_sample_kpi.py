"""Generate the synthetic sample KPI file shipped in data/sample_kpi_uk_weekly.xlsx.

The file mimics an Adobe Analytics export: one row per UK local-authority
region (named as in the population workbook's "Adobe Reference List") and
KPI, one column per week. It is entirely synthetic:

- 104 weeks from Monday 1 January 2024, two KPIs ("Sign-ups", "Visits");
- shared seasonality, ITV-region-level co-movement and local noise;
- a planted +8% uplift on "Sign-ups" in the Tyne Tees and Border ITV regions
  over the final 8 weeks (from 3 November 2025) — a known answer to test against;
- one week (12 August 2024) of all-zero data, mimicking a tracking outage.

Usage:  python scripts/make_sample_kpi.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
WORKBOOK = (
    ROOT / "data" / "Population Stats for Geo Tests - Master Sheet Only v2 (Standardised).xlsx"
)
OUT = ROOT / "data" / "sample_kpi_uk_weekly.xlsx"

N_WEEKS = 104
START = pd.Timestamp("2024-01-01")
TREATED_ITV = ("Tyne Tees", "Border")
UPLIFT = 0.08
CAMPAIGN_WEEKS = 8
OUTAGE = pd.Timestamp("2024-08-12")


def main() -> None:
    rng = np.random.default_rng(20251103)
    uk = pd.read_excel(WORKBOOK, sheet_name="UK", engine="calamine")
    uk = uk.dropna(subset=["Adobe Reference List", "Total Population", "ITV Regions"])
    weeks = pd.date_range(START, periods=N_WEEKS, freq="7D")
    t = np.arange(N_WEEKS)

    season = 1 + 0.12 * np.sin(2 * np.pi * (t - 10) / 52) + 0.05 * np.cos(4 * np.pi * t / 52)
    season[weeks.isocalendar().week.isin([51, 52]).to_numpy()] *= 0.8
    trend = 1 + 0.0015 * t

    itv_factor = {}
    for itv in sorted(uk["ITV Regions"].astype(str).unique()):
        shocks = rng.normal(0, 0.025, N_WEEKS)
        series = np.zeros(N_WEEKS)
        for i in range(1, N_WEEKS):
            series[i] = 0.6 * series[i - 1] + shocks[i]
        itv_factor[itv] = 1 + series

    campaign = t >= N_WEEKS - CAMPAIGN_WEEKS
    rows = []
    for _, la in uk.iterrows():
        pop = float(la["Total Population"])
        itv = str(la["ITV Regions"])
        rate = rng.uniform(1.2, 1.8)
        expected = pop / 1000 * rate * season * trend * itv_factor[itv]
        signups = expected * rng.lognormal(0, 0.06, N_WEEKS)
        if itv in TREATED_ITV:
            signups = np.where(campaign, signups * (1 + UPLIFT), signups)
        visits = signups * rng.uniform(18, 24) * rng.lognormal(0, 0.04, N_WEEKS)
        for metric, values in (("Sign-ups", signups), ("Visits", visits)):
            values = np.round(values).astype(float)
            values[weeks == OUTAGE] = 0.0
            rows.append([la["Adobe Reference List"], metric, *values])

    frame = pd.DataFrame(rows, columns=["Region", "Metric", *weeks.to_pydatetime()])
    frame.to_excel(OUT, index=False)
    print(f"Wrote {OUT} ({len(frame)} rows × {N_WEEKS} weeks)")


if __name__ == "__main__":
    main()

"""End-to-end tests of streamlit_app.py with Streamlit's AppTest (no browser).

Drives the real app with the bundled synthetic sample (data/sample_kpi_uk_weekly.xlsx,
+8% planted in Tyne Tees and Border over the final 8 weeks). Bayesian sampling is
replaced by a fast fake sampler; everything else runs for real.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from geotestlab.app import ui
from geotestlab.app.design_file import design_to_json
from geotestlab.app.state import K, collect_design

ROOT = Path(__file__).resolve().parents[1]
APP = str(ROOT / "streamlit_app.py")
SAMPLE = ROOT / "data" / "sample_kpi_uk_weekly.xlsx"
XLSX = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
PRE = (date(2024, 1, 1), date(2025, 10, 27))
TEST = (date(2025, 11, 3), date(2025, 12, 22))


def _app() -> AppTest:
    at = AppTest.from_file(APP, default_timeout=600)
    at.run()
    assert not at.exception, at.exception
    return at


def _ok(at: AppTest) -> None:
    assert not at.exception, [e.value for e in at.exception]


def _load_sample(at: AppTest) -> None:
    at.file_uploader(key=K.KPI_FILE).set_value(("sample_kpi.xlsx", SAMPLE.read_bytes(), XLSX))
    at.run()
    _ok(at)


def _match_itv(at: AppTest) -> None:
    at.selectbox(key=K.GEO_LEVEL).select("ITV Regions").run()
    at.multiselect(key=K.TEST).select("Tyne Tees").select("Border").run()
    at.button(key="design_run").click().run()
    _ok(at)


def _goto(at: AppTest, tab: str) -> None:
    at.session_state[K.TABS] = tab
    at.run()
    _ok(at)


def _click(at: AppTest, key: str, tab: str) -> None:
    # A browser keeps the open tab between runs; AppTest doesn't, so re-select it.
    at.session_state[K.TABS] = tab
    at.button(key=key).click().run()
    _ok(at)


def test_opens_with_sidebar_and_tabs_and_no_data():
    at = _app()
    assert [t.label for t in at.tabs] == ui.TABS
    assert any("Design your test and control groups" in m.value for m in at.markdown)
    # Demographic matching works before any KPI file is uploaded.
    assert at.selectbox(key=K.MARKET).value == "UK"
    for tab in ui.TABS[1:4]:
        _goto(at, tab)
        assert at.info, f"{tab} should explain what's missing"


def test_design_validate_impact_bayesian_flow(monkeypatch):
    import arviz as az

    from geotestlab.app import tab_bayesian
    from geotestlab.bayesian import run_bayesian as real_run_bayesian

    def fake_builder(X, y, prior_sigmas, use_ar1_errors):
        return X.shape[1]

    def fake_sampler(n_features, chains, draws, **kwargs):
        rng = np.random.default_rng(1)
        posterior = {
            "intercept": rng.normal(0, 0.05, (chains, draws)),
            "coeffs": rng.normal(1 / n_features, 0.05, (chains, draws, n_features)),
            "sigma": np.abs(rng.normal(0.3, 0.02, (chains, draws))),
        }
        return az.from_dict(
            posterior=posterior, sample_stats={"diverging": np.zeros((chains, draws), bool)}
        )

    def fast_run_bayesian(**kwargs):
        return real_run_bayesian(**kwargs, model_builder_fn=fake_builder, sampler_fn=fake_sampler)

    monkeypatch.setattr(tab_bayesian, "run_bayesian", fast_run_bayesian)

    at = _app()
    _load_sample(at)
    assert at.selectbox(key=K.METRIC).value == "Sign-ups"
    assert at.session_state[K.FREQ] == "weekly"
    assert at.session_state[K.EXCLUDED] == [date(2024, 8, 12)]  # outage pre-selected

    _match_itv(at)
    match = at.session_state[K.MATCH]
    assert match["test_regions"] == ["Border", "Tyne Tees"]
    assert match["control_regions"] and not set(match["control_regions"]) & {"Border", "Tyne Tees"}
    assert any("Your groups" in m.value for m in at.markdown)

    _goto(at, ui.TAB_VALIDATE)
    _click(at, "validate_run", ui.TAB_VALIDATE)
    runs = at.session_state[K.VALIDATION]["runs"]
    assert [r.key for r in runs] == ["matched", "data_optimised"] and all(r.ok for r in runs)

    at.session_state[K.I_PRE] = PRE
    at.session_state[K.I_TEST] = TEST
    _goto(at, ui.TAB_IMPACT)
    _click(at, "impact_run", ui.TAB_IMPACT)
    runs = at.session_state[K.IMPACT]["runs"]
    for run in runs:
        assert 4 < run.result["uplift_pct"] < 12

    _goto(at, ui.TAB_BAYES)
    # The excluded outage week leaves a gap in the pre-period, so AR(1) starts off.
    assert at.session_state[K.B_AR1] is False
    _click(at, "bayes_run", ui.TAB_BAYES)
    bayes = at.session_state[K.BAYES]
    assert bayes["method"] == "matched" and 0 <= bayes["prob_pos"] <= 1
    stale = "changed the settings since this run"
    assert not any(stale in i.value for i in at.info)
    # The 94% range in % uses the headline uplift's denominator (predictive total).
    expected = bayes["mean_uplift"] / (bayes["uplift_pct"] / 100)
    low, high = bayes["uplift_pi_lower"], bayes["uplift_pi_upper"]
    shown = next(m.value for m in at.metric if m.label == "94% range")
    assert shown == (
        f"{ui.fmt_pct(100 * low / expected, signed=True)} to "
        f"{ui.fmt_pct(100 * high / expected, signed=True)}"
    )

    # Switching AR(1) on with a gap explains why and blocks the run instead of failing.
    at.session_state[K.B_AR1] = True
    _goto(at, ui.TAB_BAYES)
    assert at.button(key="bayes_run").disabled
    assert any("unbroken pre-test period" in w.value for w in at.warning)
    # The previous posterior is still shown, flagged as from the old settings.
    assert any(stale in i.value for i in at.info)


def test_design_file_restores_everything_in_a_new_session():
    at = _app()
    _load_sample(at)
    _match_itv(at)
    at.session_state[K.I_PRE] = PRE
    at.session_state[K.I_TEST] = TEST
    at.text_input(key=K.DESIGN_NAME).input("North test").run()
    _ok(at)
    saved_match = dict(at.session_state[K.MATCH])
    keys = [v for k, v in vars(K).items() if not k.startswith("_") and isinstance(v, str)]
    session = {k: at.session_state[k] for k in keys if k in at.session_state}
    design = collect_design(session, {"name": "sample_kpi.xlsx"})
    payload = design_to_json(design).encode("utf-8")

    fresh = _app()
    _load_sample(fresh)
    fresh.file_uploader(key=K.DESIGN_UPLOAD).set_value(("design.json", payload, "application/json"))
    fresh.run()
    _ok(fresh)
    restored = fresh.session_state[K.MATCH]
    assert restored["test_regions"] == saved_match["test_regions"]
    assert restored["control_regions"] == saved_match["control_regions"]
    assert fresh.selectbox(key=K.GEO_LEVEL).value == "ITV Regions"
    assert fresh.session_state[K.I_TEST] == TEST
    assert fresh.text_input(key=K.DESIGN_NAME).value == "North test"
    assert any("Loaded design" in s.value for s in fresh.success)
    assert any("Your groups" in m.value for m in fresh.markdown)


def test_bad_design_file_shows_an_error_not_a_crash():
    at = _app()
    at.file_uploader(key=K.DESIGN_UPLOAD).set_value(
        ("nope.json", json.dumps({"hello": "world"}).encode(), "application/json")
    )
    at.run()
    _ok(at)
    assert any("isn't a GeoTestLab design" in e.value for e in at.error)


@pytest.mark.parametrize("setup", ["pick_both", "rules"])
def test_other_group_building_modes(setup):
    at = _app()
    at.selectbox(key=K.GEO_LEVEL).select("ITV Regions").run()
    at.session_state[K.SETUP] = setup
    at.run()
    _ok(at)
    if setup == "pick_both":
        at.multiselect(key=K.TEST).select("Border").run()
        at.multiselect(key=K.CTRL).select("Central").select("Granada").run()
    at.button(key="design_run").click().run()
    _ok(at)
    match = at.session_state[K.MATCH]
    assert match["setup_mode"] == setup and match["test_regions"] and match["control_regions"]


def test_kpi_history_matching():
    at = _app()
    _load_sample(at)
    at.radio(key=K.BASIS).set_value("kpi_history").run()
    _ok(at)
    assert at.session_state[K.KP_WINDOW][0] == date(2024, 1, 1)
    options = at.multiselect(key=K.TEST).options
    assert len(options) == 216  # Adobe regions straight from the KPI file
    at.multiselect(key=K.TEST).select("Hartlepool (United Kingdom)").run()
    at.button(key="design_run").click().run()
    _ok(at)
    assert at.session_state[K.MATCH]["basis"] == "kpi_history"
    _goto(at, ui.TAB_VALIDATE)
    _click(at, "validate_run", ui.TAB_VALIDATE)
    assert any(r.ok for r in at.session_state[K.VALIDATION]["runs"])


def test_multi_level_kpi_layout():
    """Raw key + several region levels + a 'Metric' column, as some Adobe exports are."""
    import io

    import pandas as pd

    sample = pd.read_excel(SAMPLE)
    uk = pd.read_excel(
        ROOT / "data" / "Population Stats for Geo Tests - Master Sheet Only v2 (Standardised).xlsx",
        sheet_name="UK",
    )
    itv = dict(zip(uk["Adobe Reference List"], uk["ITV Regions"]))
    multi = sample.rename(columns={"Region": "Adobe Region"})
    multi.insert(0, "Key", range(len(multi)))
    multi.insert(2, "ITV Region", multi["Adobe Region"].map(itv))
    buffer = io.BytesIO()
    multi.to_excel(buffer, index=False)

    at = _app()
    at.file_uploader(key=K.KPI_FILE).set_value(("multi.xlsx", buffer.getvalue(), XLSX))
    at.run()
    _ok(at)
    assert at.selectbox(key=K.KPI_METRIC_COL).value == "Metric"
    assert at.selectbox(key=K.KPI_REGION_COL).value == "Adobe Region"
    assert at.selectbox(key=K.METRIC).options == ["Sign-ups", "Visits"]

    # KPI-history matching at the ITV level of the same file.
    at.selectbox(key=K.KPI_REGION_COL).select("ITV Region").run()
    at.radio(key=K.BASIS).set_value("kpi_history").run()
    _ok(at)
    assert len(at.multiselect(key=K.TEST).options) == 14


def test_changing_market_clears_groups():
    at = _app()
    _match_itv(at)
    assert at.session_state[K.MATCH]
    at.selectbox(key=K.MARKET).select("Ireland").run()
    _ok(at)
    assert K.MATCH not in at.session_state

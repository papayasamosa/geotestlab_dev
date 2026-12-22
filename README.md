# GeoTestLab

Design, validate and measure geographic (geo) marketing tests — no coding required.

```bash
streamlit run streamlit_app.py
```

## What the app does

One page: an always-open **sidebar** for your data, regions and design file, and four
**tabs** that follow a geo test from plan to read-out.

| Where | What you do |
|---|---|
| Sidebar → **Data** | Upload the KPI export from Adobe Analytics (.xlsx), pick the KPI. Weekly vs daily is detected; tracking-outage dates are pre-selected for exclusion. |
| Sidebar → **Regions** | Match on **demographics** (market + geography level from the bundled population workbook) or on **KPI history** (the shape of each region's own KPI). |
| Sidebar → **Design file** | **Save** the whole design to a small `.json` file, or **load** one to restore it. |
| **1 · Design groups** | Pick test regions; the app finds the best-matched controls (or pick both groups yourself, or build both from rules). Review balance, download region assignments. |
| **2 · Validate design** | Before launch: can the controls predict the test regions on history? Prediction error, bias, a "noise band" from fake tests, and the smallest uplift the test could detect. |
| **3 · Measure impact** | After the test: actual vs predicted over the test period, uplift and a p-value against fake tests — without Bayesian modelling. |
| **4 · Bayesian TBR** | The same read-out with Bayesian time-based regression: uplift, 94% range, P(uplift > 0), MCMC diagnostics. |
| **Help** | Workflow, KPI file format and glossary. |

### Saving and reopening a design

The design file stores the region universe, the exact test and control groups, and every
setting on every tab (dates, test length, exclusions, Bayesian options). It never stores KPI
data. To come back to a test: upload the KPI file (a newer export is fine), then load the
design file — nothing has to be re-picked. If the KPI file differs from the one the design was
saved with, the sidebar says so.

### Try it with the sample

`data/sample_kpi_uk_weekly.xlsx` is **synthetic** data in the Adobe export layout (UK local
authorities, 104 weeks, KPIs "Sign-ups" and "Visits") with a planted **+8%** uplift in the
Tyne Tees and Border ITV regions over the last 8 weeks (from 3 Nov 2025) and one fake
tracking outage (12 Aug 2024). Choose *UK · ITV Regions*, test = Tyne Tees + Border, and
the impact tab recovers ≈ +7%. Regenerate it with `python scripts/make_sample_kpi.py`.

## Run locally

Python 3.11 (3.12 also works for the app). Install the pinned dependencies from your
organisation's package registry, then:

```bash
python -m pip install -r requirements.txt
streamlit run streamlit_app.py
```

On Windows without a C++ compiler, PyMC automatically samples with the Numba backend
(the first Bayesian run spends ~30 s compiling, then runs in seconds).

Coding agents on Windows: follow `AGENTS.md` (put virtual environments and caches on a
non-system drive where one exists).

## Deploy to Streamlit Community Cloud

See **[docs/deploy-streamlit-cloud.md](docs/deploy-streamlit-cloud.md)**. In short: private
GitHub repository, main file `streamlit_app.py`, Python 3.11 under *Advanced settings*,
keep the app **private** and invite viewers by email. `packages.txt` installs `g++` so PyMC
compiles its sampler.

## Code layout

```
streamlit_app.py            entry point (page config, tabs)
.streamlit/config.toml      theme and server settings
geotestlab/app/             the Streamlit app
  app.css                   cards, status bar, sidebar and spacing (colours are in config.toml)
  sidebar.py                data / regions / design file, status bar + shared AppContext
  tab_design.py             1 · Design groups
  tab_validate.py           2 · Validate design
  tab_impact.py             3 · Measure impact
  tab_bayesian.py           4 · Bayesian TBR
  tab_help.py               Help
  analysis_ui.py            shared result cards, charts and expanders for tabs 2–3
  design_file.py            design JSON schema: build / parse / validate   (no Streamlit)
  state.py                  session keys + design <-> session mapping       (no Streamlit)
  matching_flow.py          matching run loop, universes, exports           (no Streamlit)
  analysis_flow.py          KPI mapping, method runs, MDE curve, tables     (no Streamlit)
  charts.py                 Plotly figures                                  (no Streamlit)
  loaders.py                st.cache_data wrappers for workbook + uploads
geotestlab/matching/        matching strategies and metrics                 (no Streamlit)
geotestlab/validation/      counterfactual validation, placebo, confidence  (no Streamlit)
geotestlab/bayesian/        Bayesian TBR (PyMC)                             (no Streamlit)
geotestlab/data/            KPI ingestion, region mapping, period quality   (no Streamlit)
data/                       population workbook (+ synthetic sample KPI file)
geotestmatch.py             previous full-workflow app (legacy, see below)
```

The analysis engine (`matching`, `validation`, `bayesian`, `data`) is unchanged from the
previous app apart from Bayesian sampling now running chains sequentially on Windows and
using Numba when no C++ compiler is present. The new app only orchestrates and displays it.

### Legacy app

`geotestmatch.py` is the previous app (entry screen, power & test sizing, Meta media
delivery, effect plausibility, design recommendation and frozen experiment records). It is
kept, its code untouched (it only picks up the new colours), so nothing is lost and its tests
keep passing. Run it with
`streamlit run geotestmatch.py`. Those extra modules remain in `geotestlab/power`,
`geotestlab/media`, `geotestlab/effect`, `geotestlab/recommendation` and
`geotestlab/experiment` if any of them should be brought into the new app later.

## Tests

```bash
python -m pip install -r requirements-dev.txt
pytest tests/test_app_design_file.py tests/test_app_flows.py tests/test_streamlit_app.py -q
pytest -q -m "not slow"          # whole suite, including the legacy app
ruff check . && ruff format --check .
```

`tests/test_streamlit_app.py` drives the real app with Streamlit's AppTest (upload → match →
validate → impact → Bayesian → save → reload in a new session).

## Dependency management

Canonical lock platform: Linux, Python 3.11. `requirements.txt` and `requirements-dev.txt`
are generated from `pyproject.toml`; do not edit them by hand:

```bash
python -m piptools compile --extra=bayesian --strip-extras --annotation-style=line --no-emit-index-url --no-emit-options --no-emit-trusted-host --output-file=requirements.txt pyproject.toml
python -m piptools compile --extra=bayesian --extra=dev --strip-extras --annotation-style=line --no-emit-index-url --no-emit-options --no-emit-trusted-host --output-file=requirements-dev.txt pyproject.toml
```

The app needs Streamlit ≥ 1.60 (keyed tabs, `persist_state`); the lock pins 1.60.0.

## Methodology caveat

A specialised tool for practitioners: understand the method before relying on results. See
the [user guide](docs/user/getting-started.md), [power guide](docs/methodology/power-analysis.md)
and [limitations](docs/methodology/limitations.md). Product requirements live in
`docs/product/`.

## Licence and release posture

No licence has been selected. Do not redistribute until the owner/legal decision in
[release-readiness.md](docs/release-readiness.md) is resolved.

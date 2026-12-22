# Deploy GeoTestLab to Streamlit Community Cloud

## Before you start

- **Keep it private.** Deploy from a **private** GitHub repository so the app is private by
  default, and never switch it to public: the app, the population workbook and anything
  uploaded to it must not be reachable by anyone on the internet. If you're unsure whether
  this hosting is approved for your data, check before deploying.
- Community Cloud allows **one private app per workspace**.
- Limits (as published): up to 2 CPU cores and about 2.7 GB of memory per app. Apps sleep
  after 12 hours without visitors; anyone with access can wake them.
- Uploaded files live only in the user's browser session; nothing is stored between
  sessions. That is why the design file exists — save it to your own (approved) storage.

## Files Community Cloud uses

| File | Purpose |
|---|---|
| `streamlit_app.py` | Main file path. |
| `requirements.txt` | Python packages (pinned, Python 3.11). |
| `packages.txt` | `g++` — lets PyMC compile its sampler (fast Bayesian TBR). |
| `.streamlit/config.toml` | Theme, 50 MB upload limit, no usage stats. |
| `data/…Population Stats… v2 (Standardised).xlsx` | Bundled population workbook (required). |
| `data/sample_kpi_uk_weekly.xlsx` | Synthetic sample, offered as a download in the sidebar (optional). |

## Steps

1. Push the repository to a private GitHub repository you can connect to Community Cloud.
2. On share.streamlit.io: **Create app** → choose the repository and branch → main file path
   `streamlit_app.py`.
3. **Advanced settings** → Python version **3.11** (the lock files are built for 3.11; the
   Python version can't be changed later without redeploying). No secrets are needed.
4. **Deploy.** The first build installs PyMC and friends and takes a few minutes.
5. **Share** → keep the app private and add viewers by email. They sign in with Google or a
   one-time emailed link.

## Smoke test after deploying

1. Sidebar → *Sample KPI file (synthetic)* → download it, then upload it.
2. Sidebar → Geography level *ITV Regions*. Tab 1: test regions *Tyne Tees* and *Border* →
   **Find matched controls**.
3. Tab 2 → **Run validation** (under a minute).
4. Tab 3: set the test period to 3 Nov 2025 – 22 Dec 2025 (pre-test ending 27 Oct 2025) →
   **Measure impact**. Expect roughly +7% uplift.
5. Tab 4 → **Run Bayesian TBR** (Quick check first). Expect P(uplift > 0) close to 100%.
6. Sidebar → **Save design file**, reload the page, upload the sample again, load the
   design: the groups and dates come back.

## Troubleshooting

- *"This app has gone over its resource limits"* — the Standard Bayesian profile with many
  controls can be heavy; use **Quick check**, fewer controls, or reboot the app.
- *Bayesian TBR very slow* — check the build log shows `g++` installed from `packages.txt`;
  without a compiler the app falls back to the Numba backend, which is slower to start.
- *Regions not mapping* — KPI region names must match the population workbook's
  *Adobe Reference List* (see the Help tab); the sidebar's *Data checks* lists unmapped names.

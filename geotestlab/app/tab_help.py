"""Help: the workflow, file formats and the design file."""

from __future__ import annotations

import streamlit as st

from geotestlab.app import ui

WORKFLOW = """
### The workflow

| Step | Where | What you do |
|---|---|---|
| Load data | Sidebar → **Data** | Upload the KPI export from Adobe Analytics and pick the KPI. |
| Choose regions | Sidebar → **Regions** | Match on **demographics** (market + geography level from the built-in population workbook) or on **KPI history**. |
| 1 · Design groups | Tab 1 | Pick test regions; the app finds the best-matched controls. Check the balance, then **save the design file**. |
| 2 · Validate design | Tab 2 | Before launch: can the controls predict the test regions? What effect size could the test detect? |
| 3 · Measure impact | Tab 3 | After the test: actual vs predicted uplift, compared with fake tests on history. |
| 4 · Bayesian TBR | Tab 4 | A probability range for the uplift and the chance it is positive. |

### Coming back to a design

1. Upload the KPI file (a newer export with the test period in it is fine).
2. Sidebar → **Design file** → load the `.json` you saved.

Your regions, groups, dates and every setting are restored — no re-picking. The design file
holds names, dates and settings only, never KPI data, so it is safe to share with colleagues.
If the KPI file differs from the one the design was saved with, the sidebar tells you.
"""

FORMATS = """
### KPI file format (.xlsx)

Export one row per region (and KPI), one column per week or day. Date headers must be real
dates (or text Excel recognises as dates).

**Simple layout** — region, metric, then dates:

| Region | Metric | 06/01/2025 | 13/01/2025 | … |
|---|---|---|---|---|
| Hartlepool (United Kingdom) | Sign-ups | 112 | 98 | … |

**Multi-level layout** — a raw key, one or more region levels, a column named `Metric`, then
dates. You choose which level to add up to in the sidebar.

| Postcode | TV Region | Metric | 06/01/2025 | … |
|---|---|---|---|---|

For **demographic** matching, region names must match the *Adobe Reference List* column in the
population workbook (e.g. `Hartlepool (United Kingdom)`) — this is how Adobe Analytics names
regions, and the app maps them up to the geography level you chose. The sidebar's
**Data checks** lists anything that didn't map.

### Glossary

- **Test / control regions** — test regions get the campaign; controls don't and are used to
  predict what the test regions would have done without it.
- **SMD** — standardised mean difference: how different test and control are on a feature, in
  standard deviations. Below 0.2 is well balanced.
- **Counterfactual** — the predicted KPI for the test regions with no campaign.
- **Fake test (placebo)** — the same measurement run on a past window when nothing happened;
  shows how big "effects" pure noise produces.
- **sMAPE** — average percentage prediction error.
- **Detectable uplift (MDE)** — the smallest true effect the test catches 80% of the time.
- **Bayesian TBR** — time-based regression with full uncertainty; AR(1) allows for runs of
  high or low weeks.
"""


def render(_ctx) -> None:
    ui.page_header("How to use GeoTestLab", "A quick guide to the workflow, files and terms.")
    left, right = st.columns(2, gap="medium")
    with left, ui.card("help_workflow"):
        st.markdown(WORKFLOW)
    with right, ui.card("help_formats"):
        st.markdown(FORMATS)

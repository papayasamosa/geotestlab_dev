"""GeoTestLab — Streamlit entry point.

Run locally:            streamlit run streamlit_app.py
Streamlit Cloud:        set the main file path to ``streamlit_app.py``.

Workflow: sidebar (data, regions, design file) + four step tabs (design groups,
validate, measure impact, Bayesian TBR). See ``geotestlab/app/__init__.py``.
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st

st.set_page_config(
    page_title="GeoTestLab",
    page_icon=":material/travel_explore:",
    layout="wide",
    initial_sidebar_state="expanded",
)

from geotestlab.app import (  # noqa: E402
    tab_bayesian,
    tab_design,
    tab_help,
    tab_impact,
    tab_validate,
    ui,
)
from geotestlab.app.sidebar import render_sidebar, render_status_bar  # noqa: E402
from geotestlab.app.state import K  # noqa: E402

st.html(Path(__file__).parent / "geotestlab" / "app" / "app.css")

ctx = render_sidebar()
render_status_bar(ctx)
ui.show_flash()

RENDERERS = {
    ui.TAB_DESIGN: tab_design.render,
    ui.TAB_VALIDATE: tab_validate.render,
    ui.TAB_IMPACT: tab_impact.render,
    ui.TAB_BAYES: tab_bayesian.render,
    ui.TAB_HELP: tab_help.render,
}
if st.session_state.get(K.TABS) not in ui.TABS:
    st.session_state[K.TABS] = ui.TAB_DESIGN
tabs = st.tabs(ui.TABS, key=K.TABS, on_change="rerun")
for label, tab in zip(ui.TABS, tabs):
    # Only the open tab runs, so switching tabs stays fast.
    if tab.open:
        with tab:
            RENDERERS[label](ctx)

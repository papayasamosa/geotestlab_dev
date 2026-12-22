"""GeoTestLab Streamlit app (the ``streamlit_app.py`` entry point).

Layout:

- ``design_file`` — save/load a geo-test design as JSON (pure, no Streamlit).
- ``state`` — session-state keys and the design <-> session mapping (pure; works
  on any ``MutableMapping`` so it is testable with a plain ``dict``).
- ``matching_flow`` — runs the matching strategies for the Design tab (pure).
- ``analysis_flow`` — KPI-to-geography mapping, validation / impact method runs,
  detectability curve and Excel exports (pure).
- ``charts`` — Plotly figure builders (pure).
- ``loaders`` — ``st.cache_data`` wrappers around the bundled workbook and
  uploaded KPI file.
- ``ui`` — small shared Streamlit helpers.
- ``sidebar`` and ``tab_*`` — the screens.

The analysis itself lives in the Streamlit-free packages (``geotestlab.matching``,
``geotestlab.validation``, ``geotestlab.bayesian``, ``geotestlab.data``); this
package only orchestrates and displays it.
"""

APP_VERSION = "1.0.0"

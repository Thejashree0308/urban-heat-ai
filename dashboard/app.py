"""Urban Heat AI - six-page Streamlit dashboard foundation (Phase 10.5B).

Run from the project root:

    streamlit run dashboard/app.py

This entrypoint only defines navigation.  Every page lives in
``dashboard/views/`` and reads the shared read-only service layer under
``dashboard/services/``; nothing here retrains a model, recomputes SHAP, or
writes into the project.  ``st.set_page_config`` is called only here so pages
can also be exercised directly through Streamlit's ``AppTest`` harness.
"""

from __future__ import annotations

import sys
from pathlib import Path

import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[key] = "1"

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dashboard.services.config import navigation_pages  # noqa: E402

st.set_page_config(
    page_title="Urban Heat AI · Dashboard",
    layout="wide",
    initial_sidebar_state="expanded",
)

_NAVIGATION = [
    st.Page(page.file, title=page.title, default=page.default)
    for page in navigation_pages()
]

navigation = st.navigation(_NAVIGATION, position="sidebar")
st.sidebar.caption("[Data credits](https://github.com/Thejashree0308/urban-heat-ai/blob/streamlit-cloud/README.md#attribution-and-changes)")
navigation.run()

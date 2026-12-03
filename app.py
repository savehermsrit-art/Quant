import logging
import os

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, "2")

import streamlit as st

from dashboard.common import resource_bar
from dashboard.data_train import datasets_view, training_view
from dashboard.detect import detection
from dashboard.results import overview, performance, comparison, circuits, coverage
from src.runtime import logging_setup

st.set_page_config(page_title="Quantum Network Intrusion Detection System", page_icon="◈", layout="wide")
logging_setup()
st.markdown("""
<style>
.block-container {max-width: 1240px; padding-top: 2.5rem;}
[data-testid="stSidebar"] {border-right: 1px solid #26374d;}
[data-testid="stMetric"] {background: #111d30; border: 1px solid #293a51; border-radius: 12px; padding: .85rem 1rem;}
.hero {border: 1px solid #293a51; border-left: 3px solid #46dbbf; border-radius: 12px; padding: 1.25rem 1.4rem;
    margin-bottom: 1.25rem; background: radial-gradient(ellipse at top right,#153448,#101b2c 65%);}
.hero h1 {font-size: clamp(1.8rem, 4vw, 3rem); line-height: 1.12; margin: .3rem 0;}
.hero p {color: #b7cadc; margin: 0;}
.eyebrow {color: #46dbbf; font-size: .76rem; letter-spacing: .14em; font-weight: 750;}
</style>
<div class="hero"><div class="eyebrow">LOCAL QUANTUM MACHINE LEARNING PLATFORM</div>
<h1>Quantum Network Intrusion Detection System</h1>
<p>Train and evaluate quantum classifiers on recorded network flows.</p></div>
""", unsafe_allow_html=True)

pages = {"Overview": overview, "Dataset Management": datasets_view, "Quantum Model Training": training_view,
         "Intrusion Detection": detection, "Model Performance": performance, "Model Comparison": comparison,
         "Quantum Circuit Explorer": circuits, "Attack Coverage": coverage}
with st.sidebar:
    st.caption("QML-NIDS / WORKSPACE")
    page = st.radio("Navigation", list(pages), label_visibility="collapsed")
    st.divider()
    resource_bar()
try:
    pages[page]()
except Exception as error:
    logging.exception("Dashboard page failed: %s", page)
    st.error(str(error) or "The operation failed. See logs/qml-nids.log for details.")


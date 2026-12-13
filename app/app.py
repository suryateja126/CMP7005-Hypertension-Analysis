"""
Hypertension Risk Explorer - Streamlit application
CMP7005 PRAC1 | Kapuluru Surya Teja (20372913)

An educational decision-support tool that lets GPs and practice nurses explore
patterns in anonymised patient data. It is NOT a diagnostic or prediction tool.

Run from the project root with:  streamlit run app/app.py
"""

import os
import sys

import pandas as pd
import streamlit as st

# Allow importing from the project root (src/preprocessing.py)
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(PROJECT_ROOT)

from src import preprocessing as pp  # noqa: E402

DATA_PATH = os.path.join(PROJECT_ROOT, "data", "hypertension_dataset_5000.csv")

# ---------------------------------------------------------------------------
# Page setup
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Hypertension Risk Explorer",
                   page_icon="🩺", layout="wide")


@st.cache_data
def load_and_prepare(path):
    """Load the raw data and apply the same preprocessing as the notebook.
    Cached so it only runs once per session."""
    raw = pd.read_csv(path)
    return raw, pp.preprocess(raw)


raw_df, df = load_and_prepare(DATA_PATH)

# ---------------------------------------------------------------------------
# Sidebar navigation
# ---------------------------------------------------------------------------
st.sidebar.title("🩺 Hypertension Risk Explorer")
page = st.sidebar.radio("Go to", ["Home", "Data Overview", "Explore Risk Factors"])
st.sidebar.markdown("---")
st.sidebar.caption("CMP7005 PRAC1 · Educational tool only")

# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------
if page == "Home":
    st.title("Hypertension Risk Explorer")
    st.write(
        "This tool helps clinical staff explore which demographic, lifestyle "
        "and clinical factors are associated with hypertension in an anonymised "
        f"population of **{len(df):,} primary care patients**."
    )
    st.subheader("How to use")
    st.markdown(
        "- **Data Overview:** key figures about the patient population and how "
        "the data was prepared.\n"
        "- **Explore Risk Factors:** filter patients and compare hypertension "
        "rates across different factors."
    )

elif page == "Data Overview":
    st.title("Data Overview")
    st.info("Section under development.")

elif page == "Explore Risk Factors":
    st.title("Explore Risk Factors")
    st.info("Section under development.")
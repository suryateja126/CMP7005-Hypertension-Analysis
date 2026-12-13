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
import plotly.express as px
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
    st.write("A summary of the patient population and how the data was prepared.")

    # --- Key figures -------------------------------------------------------
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Patients", f"{len(df):,}")
    col2.metric("Hypertension prevalence", f"{df['HTN_Flag'].mean() * 100:.1f}%")
    col3.metric("Median age", f"{df['Age'].median():.1f} years")
    col4.metric("Family history of HTN", f"{df['Family_History_Flag'].mean() * 100:.1f}%")

    st.markdown("---")

    # --- Demographics ------------------------------------------------------
    st.subheader("Demographics")
    left, right = st.columns(2)

    age_summary = (df.groupby("Age_Group", observed=False)
                   .agg(Patients=("HTN_Flag", "size"),
                        HTN_Rate=("HTN_Flag", "mean"))
                   .reset_index())
    age_summary["HTN_Rate"] = (age_summary["HTN_Rate"] * 100).round(1)

    fig_age = px.bar(age_summary, x="Age_Group", y="Patients",
                     title="Patients by Age Group",
                     labels={"Age_Group": "Age group"},
                     color_discrete_sequence=["steelblue"])
    left.plotly_chart(fig_age, width="stretch")

    gender_counts = df["Gender"].value_counts().reset_index()
    gender_counts.columns = ["Gender", "Patients"]
    fig_gender = px.pie(gender_counts, names="Gender", values="Patients",
                        title="Gender Split", hole=0.4,
                        color_discrete_sequence=["#e377c2", "steelblue"])
    right.plotly_chart(fig_gender, width="stretch")

    # --- Hypertension overview --------------------------------------------
    st.subheader("Hypertension in the Population")
    left, right = st.columns(2)

    fig_rate = px.line(age_summary, x="Age_Group", y="HTN_Rate", markers=True,
                       title="Hypertension Prevalence by Age Group (%)",
                       labels={"Age_Group": "Age group", "HTN_Rate": "% with hypertension"})
    left.plotly_chart(fig_rate, width="stretch")

    bp_order = ["Normal", "Elevated", "Stage 1 Hypertension", "Stage 2 Hypertension"]
    bp_counts = (df["BP_Category"].value_counts(normalize=True)
                 .reindex(bp_order).mul(100).round(1).reset_index())
    bp_counts.columns = ["BP_Category", "Percent"]
    fig_bp = px.bar(bp_counts, x="BP_Category", y="Percent", text="Percent",
                    title="Blood Pressure Categories (% of patients)",
                    labels={"BP_Category": ""},
                    color="BP_Category",
                    color_discrete_sequence=["#9ecae1", "#fdd49e", "#fc8d59", "#b30000"])
    fig_bp.update_layout(showlegend=False)
    right.plotly_chart(fig_bp, width="stretch")

    # --- Data preparation notes -------------------------------------------
    st.subheader("How the Data Was Prepared")
    with st.expander("Data quality and preprocessing decisions"):
        missing = pp.missing_summary(raw_df)
        st.write("**Missing values in the original data:**")
        st.dataframe(missing, width="stretch")
        st.markdown(
            "- **Alcohol (27.4% missing):** treated as *None* (non-drinker), as the "
            "data has no non-drinker category.\n"
            "- **Other numeric values (~3%):** filled with the median of patients "
            "of the same gender and age group.\n"
            "- **Salt and stress (<2%):** filled with the most common category.\n"
            "- **No duplicates** were found and **no values were removed**.\n"
            "- **Blood pressure readings define hypertension** (130/80 mmHg), so "
            "they are not shown as risk factors in this tool.\n"
            "- **No scaling** was applied; all values are in original clinical units."
        )

    with st.expander("Preview the prepared data"):
        st.dataframe(df.head(20), width="stretch")

elif page == "Explore Risk Factors":
    st.title("Explore Risk Factors")
    st.info("Section under development.")
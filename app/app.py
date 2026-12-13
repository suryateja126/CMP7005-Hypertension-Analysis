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
st.sidebar.warning(
    "**Not a diagnostic tool.** Shows population patterns only and must not be "
    "used to diagnose, predict or treat individual patients."
)
st.sidebar.caption("CMP7005 PRAC1 · Kapuluru Surya Teja · Data: anonymised clinic records")

# Disclaimer shown at the top of every page
st.error(
    "**Educational decision-support tool only.** It is not a diagnostic or "
    "prediction tool. Patterns show associations in this population, not causes. "
    "Clinical decisions must follow professional judgement and NICE guidance.",
    icon=None,
)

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

    st.subheader("Key patterns in this population")
    k1, k2, k3 = st.columns(3)
    k1.metric("Age 70+ vs 18-29", "63.2% vs 13.8%", help="Hypertension prevalence")
    k2.metric("Very high vs low salt", "53.9% vs 18.3%", help="Hypertension prevalence")
    k3.metric("Sedentary vs active", "49.3% vs 18.9%", help="Hypertension prevalence")
    st.markdown(
        "- Prevalence rises with **age**, **salt intake**, **excess weight** and "
        "**inactivity**, and with the **number of lifestyle risk factors**.\n"
        "- **Family history** adds risk at every age.\n"
        "- Patients with **Elevated** BP (10.7%) are a key group for prevention."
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
    st.write("Filter the patient population, then choose a factor to see how "
             "hypertension rates differ between groups.")

    # Factors offered to users (BP variables excluded: they define hypertension)
    CATEGORICAL_FACTORS = {
        "Age group": "Age_Group", "Gender": "Gender",
        "Family history": "Family_History_HTN", "Salt intake": "Salt_Intake",
        "Physical activity": "Physical_Activity",
        "Alcohol consumption": "Alcohol_Consumption",
        "Smoking status": "Smoking_Status", "Stress level": "Stress_Level",
        "BMI category": "BMI_Category", "Waist risk": "Waist_Risk",
        "Glucose category": "Glucose_Category",
        "Cholesterol category": "Cholesterol_Category",
        "Lifestyle risk score": "Lifestyle_Risk_Score",
    }
    NUMERIC_FACTORS = {
        "Age": "Age", "BMI": "BMI", "Waist circumference (cm)": "Waist_Circumference_cm",
        "Sleep hours": "Sleep_Hours", "Creatinine (mg/dL)": "Creatinine_mg_dL",
        "Fasting glucose (mg/dL)": "Fasting_Glucose_mg_dL",
        "Cholesterol (mg/dL)": "Cholesterol_mg_dL",
    }

    # --- Filters -----------------------------------------------------------
    with st.expander("🔎 Filter patients", expanded=True):
        f1, f2, f3 = st.columns(3)
        age_range = f1.slider("Age range", int(df["Age"].min()),
                              int(df["Age"].max()) + 1, (18, 90))
        genders = f2.multiselect("Gender", ["Female", "Male"], default=["Female", "Male"])
        family = f3.multiselect("Family history", ["No", "Yes"], default=["No", "Yes"])

    filtered = df[df["Age"].between(*age_range)
                  & df["Gender"].isin(genders)
                  & df["Family_History_HTN"].isin(family)]

    if filtered.empty:
        st.warning("No patients match these filters. Please widen your selection.")
        st.stop()

    m1, m2, m3 = st.columns(3)
    m1.metric("Patients selected", f"{len(filtered):,}")
    m2.metric("Hypertension prevalence", f"{filtered['HTN_Flag'].mean() * 100:.1f}%",
              delta=f"{(filtered['HTN_Flag'].mean() - df['HTN_Flag'].mean()) * 100:+.1f} pts vs all patients",
              delta_color="inverse")
    m3.metric("Median age", f"{filtered['Age'].median():.1f} years")

    st.markdown("---")
    tab1, tab2, tab3 = st.tabs(["Compare a factor", "Numeric measures", "Two factors together"])

    # --- Tab 1: one categorical factor ------------------------------------
    with tab1:
        label = st.selectbox("Choose a factor", list(CATEGORICAL_FACTORS))
        col = CATEGORICAL_FACTORS[label]
        summary = (filtered.groupby(col, observed=False)
                   .agg(Patients=("HTN_Flag", "size"), HTN_Rate=("HTN_Flag", "mean"))
                   .reset_index())
        summary["HTN_Rate"] = (summary["HTN_Rate"] * 100).round(1)
        summary[col] = summary[col].astype(str)

        fig = px.bar(summary, x=col, y="HTN_Rate", text="HTN_Rate",
                     hover_data={"Patients": True},
                     title=f"Hypertension prevalence by {label.lower()}",
                     labels={col: label, "HTN_Rate": "% with hypertension"},
                     color_discrete_sequence=["firebrick"])
        fig.add_hline(y=filtered["HTN_Flag"].mean() * 100, line_dash="dash",
                      annotation_text="Average of selected patients")
        st.plotly_chart(fig, width="stretch")

        small = summary[summary["Patients"] < 30]
        if not small.empty:
            st.caption(f"⚠️ Some groups have fewer than 30 patients "
                       f"({', '.join(small[col])}), so their rates are less reliable.")
        st.dataframe(summary.rename(columns={"HTN_Rate": "Hypertension %"}),
                     width="stretch", hide_index=True)

    # --- Tab 2: numeric variable ------------------------------------------
    with tab2:
        label = st.selectbox("Choose a measure", list(NUMERIC_FACTORS))
        col = NUMERIC_FACTORS[label]
        fig = px.box(filtered, x="Hypertension", y=col, color="Hypertension",
                     category_orders={"Hypertension": ["No", "Yes"]},
                     color_discrete_map={"No": "steelblue", "Yes": "firebrick"},
                     title=f"{label} by hypertension status",
                     labels={col: label})
        st.plotly_chart(fig, width="stretch")
        medians = filtered.groupby("Hypertension")[col].median()
        if len(medians) == 2:
            st.write(f"Median {label.lower()}: **{medians['No']:.1f}** without "
                     f"hypertension vs **{medians['Yes']:.1f}** with hypertension.")

    # --- Tab 3: two factors -----------------------------------------------
    with tab3:
        c1, c2 = st.columns(2)
        row_label = c1.selectbox("Rows", list(CATEGORICAL_FACTORS), index=8)
        col_label = c2.selectbox("Columns", list(CATEGORICAL_FACTORS), index=0)
        if row_label == col_label:
            st.info("Please choose two different factors.")
        else:
            rows, cols = CATEGORICAL_FACTORS[row_label], CATEGORICAL_FACTORS[col_label]
            table = (filtered.groupby([rows, cols], observed=False)["HTN_Flag"]
                     .mean().mul(100).round(1).unstack())
            table.index = table.index.astype(str)
            table.columns = table.columns.astype(str)
            fig = px.imshow(table, text_auto=True, color_continuous_scale="Reds",
                            aspect="auto", labels={"color": "% with HTN"},
                            title=f"Hypertension % by {row_label.lower()} and {col_label.lower()}")
            fig.update_xaxes(title=col_label)
            fig.update_yaxes(title=row_label)
            st.plotly_chart(fig, width="stretch")
            st.caption("Blank cells mean no patients in that combination.")
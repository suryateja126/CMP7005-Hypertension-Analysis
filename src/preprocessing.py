"""
preprocessing.py
----------------
Reusable data-loading, cleaning and feature-engineering functions for the
CMP7005 Hypertension Risk Analytics project.

Both the analysis notebook and the Streamlit app import from this file, so the
same preprocessing decisions are applied everywhere.

No scaling or normalisation is applied: values stay on their original clinical
scale so they remain interpretable during EDA.
"""

import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# Column groups
# ---------------------------------------------------------------------------
NUMERIC_COLS = [
    "Age", "BMI", "Waist_Circumference_cm", "Sleep_Hours",
    "Creatinine_mg_dL", "Fasting_Glucose_mg_dL", "Cholesterol_mg_dL",
    "Systolic_BP_mmHg", "Diastolic_BP_mmHg",
]

CATEGORICAL_COLS = [
    "Gender", "Salt_Intake", "Physical_Activity", "Alcohol_Consumption",
    "Smoking_Status", "Stress_Level", "Family_History_HTN",
    "BP_Category", "Hypertension",
]


# ---------------------------------------------------------------------------
# 1. Loading
# ---------------------------------------------------------------------------
def load_data(path):
    """Load the dataset from a CSV file. Returns None if the file is missing."""
    try:
        data = pd.read_csv(path)
        print(f"Loaded {data.shape[0]} rows and {data.shape[1]} columns from {path}")
        return data
    except FileNotFoundError:
        print(f"File not found: {path}")
        return None


# ---------------------------------------------------------------------------
# 2. Quality checks
# ---------------------------------------------------------------------------
def missing_summary(data):
    """Return a table of missing-value counts and percentages per column."""
    summary = pd.DataFrame({
        "Missing_Count": data.isna().sum(),
        "Missing_Percent": (data.isna().mean() * 100).round(2),
    })
    return summary[summary["Missing_Count"] > 0].sort_values(
        "Missing_Count", ascending=False)


def iqr_outlier_summary(data, cols):
    """Count values outside 1.5 x IQR for each numeric column."""
    rows = []
    for col in cols:
        q1, q3 = data[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        n_out = ((data[col] < lower) | (data[col] > upper)).sum()
        rows.append({"Variable": col, "Lower_Fence": round(lower, 2),
                     "Upper_Fence": round(upper, 2), "Outliers": int(n_out),
                     "Min": data[col].min(), "Max": data[col].max()})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 3. Cleaning
# ---------------------------------------------------------------------------
def remove_duplicates(data):
    """Drop exact duplicate rows and report how many were removed."""
    before = len(data)
    data = data.drop_duplicates().reset_index(drop=True)
    print(f"Duplicates removed: {before - len(data)}")
    return data


def standardise_text(data, cols):
    """Strip extra spaces and use consistent Title Case for text categories."""
    data = data.copy()
    for col in cols:
        data[col] = data[col].str.strip().str.title()
    return data

def fill_alcohol_none(data):
    """
    Treat missing Alcohol_Consumption as 'None' (non-drinker).

    The variable has no 'None' category, so a blank most plausibly means the
    patient does not drink. An indicator column (Alcohol_Missing) is kept so
    that this assumption remains transparent and can be checked later.
    """
    data = data.copy()
    data["Alcohol_Missing"] = data["Alcohol_Consumption"].isna().astype(int)
    data["Alcohol_Consumption"] = data["Alcohol_Consumption"].fillna("None")
    return data

def impute_numeric_by_group(data, cols, group_cols=("Gender",)):
    """
    Fill missing numeric values with the median of similar patients
    (same gender and 10-year age band). Falls back to the overall median.

    The Hypertension outcome is deliberately NOT used for grouping, because
    that would artificially strengthen differences between hypertensive and
    non-hypertensive patients.
    """
    data = data.copy()
    age_band = pd.cut(data["Age"], bins=[17, 29, 39, 49, 59, 69, 120])
    groups = [data[c] for c in group_cols] + [age_band]

    for col in cols:
        n_missing = data[col].isna().sum()
        group_median = data.groupby(groups, observed=True)[col].transform("median")
        data[col] = data[col].fillna(group_median).fillna(data[col].median())
        print(f"{col}: {n_missing} values imputed")
    return data

def impute_categorical_mode(data, cols):
    """Fill missing categorical values with the most frequent category (mode)."""
    data = data.copy()
    for col in cols:
        n_missing = data[col].isna().sum()
        mode_value = data[col].mode()[0]
        data[col] = data[col].fillna(mode_value)
        print(f"{col}: {n_missing} missing values filled with '{mode_value}'")
    return data

def encode_binary(data):
    """
    Create 0/1 versions of the binary variables. The original text columns
    are kept for readable charts; the flags are used for calculations.
    """
    data = data.copy()
    data["HTN_Flag"] = (data["Hypertension"] == "Yes").astype(int)
    data["Family_History_Flag"] = (data["Family_History_HTN"] == "Yes").astype(int)
    data["Male_Flag"] = (data["Gender"] == "Male").astype(int)
    return data

# Ordered levels for ordinal variables (lowest -> highest)
ORDINAL_LEVELS = {
    "Salt_Intake": ["Low", "Normal", "High", "Very High"],
    "Physical_Activity": ["Sedentary", "Light", "Moderate", "Active"],
    "Alcohol_Consumption": ["None", "Occasional", "Moderate", "Heavy"],
    "Smoking_Status": ["Never", "Former", "Current"],
    "Stress_Level": ["Low", "Moderate", "High", "Very High"],
}


def encode_ordinal(data, levels=ORDINAL_LEVELS):
    """
    Convert ordinal text columns to ordered categories (so charts show them in
    the right order) and add a numeric *_Ord column (0, 1, 2, ...) for
    correlation analysis. The original labels are kept.
    """
    data = data.copy()
    for col, order in levels.items():
        data[col] = pd.Categorical(data[col], categories=order, ordered=True)
        data[col + "_Ord"] = data[col].cat.codes
    return data

AGE_BINS = [18, 30, 40, 50, 60, 70, 120]
AGE_LABELS = ["18-29", "30-39", "40-49", "50-59", "60-69", "70+"]


def add_age_group(data):
    """
    Group age into clinically familiar 10-year bands (18-29 ... 70+).
    right=False means each band includes its lower bound, so an age of
    29.9 falls in '18-29' and exactly 30.0 falls in '30-39'.
    """
    data = data.copy()
    data["Age_Group"] = pd.cut(data["Age"], bins=AGE_BINS, labels=AGE_LABELS,
                               right=False)
    return data

def add_bmi_category(data):
    """WHO adult BMI categories: <18.5, 18.5-24.9, 25-29.9, >=30."""
    data = data.copy()
    data["BMI_Category"] = pd.cut(
        data["BMI"], bins=[0, 18.5, 25, 30, 100],
        labels=["Underweight", "Healthy", "Overweight", "Obese"], right=False)
    return data


def add_waist_risk(data):
    """
    Sex-specific waist circumference risk (WHO / NICE thresholds):
      men:   <94 cm low, 94-101.9 increased, >=102 high
      women: <80 cm low, 80-87.9 increased, >=88 high
    """
    data = data.copy()
    male = data["Gender"] == "Male"
    waist = data["Waist_Circumference_cm"]
    conditions = [
        (male & (waist >= 102)) | (~male & (waist >= 88)),
        (male & (waist >= 94)) | (~male & (waist >= 80)),
    ]
    data["Waist_Risk"] = np.select(conditions, ["High", "Increased"], default="Low")
    data["Waist_Risk"] = pd.Categorical(
        data["Waist_Risk"], categories=["Low", "Increased", "High"], ordered=True)
    return data

def add_bp_features(data):
    """
    Pulse pressure (PP) = systolic - diastolic: a marker of arterial stiffness.
    Mean arterial pressure (MAP) = diastolic + PP / 3: the average pressure
    in the arteries during one heartbeat.

    Both are derived from BP, so they DESCRIBE blood pressure patterns and are
    not treated as risk factors for hypertension.
    """
    data = data.copy()
    data["Pulse_Pressure"] = data["Systolic_BP_mmHg"] - data["Diastolic_BP_mmHg"]
    data["MAP"] = (data["Diastolic_BP_mmHg"] + data["Pulse_Pressure"] / 3).round(1)
    return data

def add_metabolic_categories(data):
    """
    Fasting glucose bands (mg/dL): Normal <100, Prediabetes range 100-125,
    Diabetes range >=126.
    Total cholesterol bands (mg/dL): Desirable <200, Borderline high 200-239,
    High >=240.
    """
    data = data.copy()
    data["Glucose_Category"] = pd.cut(
        data["Fasting_Glucose_mg_dL"], bins=[0, 100, 126, 1000],
        labels=["Normal", "Prediabetes range", "Diabetes range"], right=False)
    data["Cholesterol_Category"] = pd.cut(
        data["Cholesterol_mg_dL"], bins=[0, 200, 240, 1000],
        labels=["Desirable", "Borderline high", "High"], right=False)
    return data


def add_lifestyle_risk_score(data):
    """
    Count of unhealthy lifestyle factors (0-6): high/very high salt, sedentary,
    heavy alcohol, current smoker, high/very high stress, sleep under 6 hours.
    A simple descriptive score for exploring combined risk; it is NOT a
    validated clinical tool.
    """
    data = data.copy()
    flags = pd.DataFrame({
        "high_salt": data["Salt_Intake"].isin(["High", "Very High"]),
        "sedentary": data["Physical_Activity"] == "Sedentary",
        "heavy_alcohol": data["Alcohol_Consumption"] == "Heavy",
        "current_smoker": data["Smoking_Status"] == "Current",
        "high_stress": data["Stress_Level"].isin(["High", "Very High"]),
        "short_sleep": data["Sleep_Hours"] < 6,
    })
    data["Lifestyle_Risk_Score"] = flags.sum(axis=1).astype(int)
    return data


# ---------------------------------------------------------------------------
# Full pipeline (used by the Streamlit app)
# ---------------------------------------------------------------------------
def preprocess(raw):
    """Apply every cleaning and feature-engineering step in the same order
    as the notebook, and return the analysis-ready DataFrame."""
    data = remove_duplicates(raw)
    data = standardise_text(data, CATEGORICAL_COLS)
    data = fill_alcohol_none(data)
    data = impute_numeric_by_group(
        data, ["Waist_Circumference_cm", "Sleep_Hours", "Creatinine_mg_dL",
               "Fasting_Glucose_mg_dL", "Cholesterol_mg_dL"])
    data = impute_categorical_mode(data, ["Salt_Intake", "Stress_Level"])
    data = encode_binary(data)
    data = encode_ordinal(data)
    data = add_age_group(data)
    data = add_bmi_category(data)
    data = add_waist_risk(data)
    data = add_bp_features(data)
    data = add_metabolic_categories(data)
    data = add_lifestyle_risk_score(data)
    return data
# CMP7005-Hypertension-Analysis
Hypertension Analysis Code Structure 

# Hypertension Risk Analytics and Decision-Support Application

**Module:** CMP7005 – Programming for Data Analysis (PRAC1)
**Student:** Kapuluru Surya Teja (20372913)
**University:** Cardiff Metropolitan University – MSc Data Science and Artificial Intelligence

## Project Overview
This project analyses an anonymised dataset of 5,000 primary care patients to understand
which demographic, lifestyle and clinical factors are associated with hypertension.
It includes a full exploratory data analysis in a Jupyter Notebook and an interactive
Streamlit application designed as an educational decision-support tool for GPs and
practice nurses.

> This application is **not** a diagnostic tool. It is intended only for exploring
> and understanding patterns in population data.

## Repository Structure
```
├── data/        → original and cleaned datasets
├── notebooks/   → hypertension_analysis.ipynb (main analysis)
├── app/         → app.py (Streamlit application)
├── src/         → reusable preprocessing functions
├── requirements.txt
└── README.md
```

## How to Run
1. Clone the repository
   `git clone https://github.com/suryateja126/CMP7005-Hypertension-Analysis.git`
2. Create and activate a virtual environment
   `python -m venv .venv` then `.venv\Scripts\activate`
3. Install dependencies
   `pip install -r requirements.txt`
4. Open the notebook in `notebooks/` and run all cells
5. Run the app
   `streamlit run app/app.py`

## Tools Used
Python, pandas, NumPy, Matplotlib, Seaborn, SciPy, Plotly, Streamlit, Git & GitHub, VS Code

## 🌐 Live Application
**Try the app here:** [Hypertension Risk Explorer](https://cmp7005-hypertension-analysis-rojcwjwsrpyv2tjfsfaukq.streamlit.app/)

The app is hosted on Streamlit Community Cloud and runs directly from this repository.
It has three pages:
- **Home** – purpose of the tool and key patterns in the population
- **Data Overview** – patient numbers, demographics, hypertension prevalence and data preparation notes
- **Explore Risk Factors** – filter patients and compare hypertension rates across factors

> This is an **educational decision-support tool**, not a diagnostic or prediction tool.
>
>  If the app has been inactive, it may show a "wake up" button. Click it and wait about 30 seconds for it to load.
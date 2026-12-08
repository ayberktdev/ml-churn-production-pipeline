# ML Churn Production Pipeline

An end-to-end, production-oriented Machine Learning pipeline for predicting customer churn using the IBM Telco Customer Churn dataset.

## Project Structure

- `data/raw/` — Raw dataset files (git-ignored)
- `notebooks/01_eda.ipynb` — Exploratory Data Analysis (data types, class imbalance, leakage checks)
- `src/config.py` — Central configuration (paths, target column, dropped leakage/ID columns, feature lists)
- `src/preprocessing.py` — Data loading, stratified train/test split, and `ColumnTransformer` preprocessing pipeline
- `tests/test_preprocessing.py` — Automated `pytest` checks for pipeline output shape, nulls, and unknown categories
- `requirements.txt` — Project dependencies

## Key ML Engineering Concepts Used

- **Preventing Data Leakage:** `train_test_split(..., stratify=y)` is called *before* any imputation or scaling. `.fit_transform()` is only called on `X_train`; `X_test` and unseen inference data only see `.transform()`.
- **Handling Dirty Numeric Columns:** `Total Charges` contains whitespace strings for new customers and is parsed with `pd.to_numeric(..., errors="coerce")` so `SimpleImputer` can handle missing values safely.
- **Resilient Encoding:** `OneHotEncoder(handle_unknown="ignore")` ensures unseen categories in production do not crash the pipeline.

## Setup & Run Tests

```bash
python -m venv venv
# Windows PowerShell:
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m pytest
```
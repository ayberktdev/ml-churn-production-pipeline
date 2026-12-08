# ML Churn Production Pipeline

An end-to-end, production-oriented Machine Learning pipeline for predicting customer churn using the IBM Telco Customer Churn dataset.

## Project Structure

- `.github/workflows/ci.yml` — GitHub Actions CI workflow (lint, format check, and tests on every `push` and `pull_request` to `main`)
- `data/raw/` — Raw dataset files (git-ignored)
- `notebooks/01_eda.ipynb` — Exploratory Data Analysis (data types, class imbalance, target leakage checks)
- `src/config.py` — Central configuration (paths, target column, dropped leakage/ID columns, feature lists, split parameters)
- `src/preprocessing.py` — Data loading, stratified train/test split, and `ColumnTransformer` preprocessing pipeline
- `tests/test_preprocessing.py` — Isolated `pytest` suite using synthetic fixtures (null imputation, shape consistency, unknown category handling)
- `pyproject.toml` — `ruff` lint and formatting configuration
- `requirements.txt` — Project dependencies

## Key Engineering Decisions

- **Preventing Data Leakage:** `train_test_split(..., stratify=y)` is called *before* any imputation or scaling. `.fit_transform()` is only called on `X_train`; `X_test` and unseen inference data only see `.transform()`.
- **Handling Dirty Numeric Columns:** `Total Charges` contains whitespace strings for new customers and is parsed with `pd.to_numeric(..., errors="coerce")` so `SimpleImputer(strategy="median")` can handle missing values safely.
- **Resilient Encoding:** `OneHotEncoder(handle_unknown="ignore", sparse_output=False)` ensures unseen categories in production do not crash the pipeline.
- **CI-Ready Unit Tests:** Tests use synthetic `@pytest.fixture` DataFrames rather than local CSV files, keeping CI fast, deterministic, and independent of git-ignored data.

## Setup & Development Workflow

```bash
python -m venv venv
# Windows PowerShell:
.\venv\Scripts\Activate.ps1
# Linux / macOS:
# source venv/bin/activate

pip install -r requirements.txt
```

Before committing, run the same quality checks enforced by CI:

```bash
ruff check .
ruff format --check .
python -m pytest
```

## CI/CD Pipeline

Every `push` and `pull_request` targeting `main` triggers the GitHub Actions workflow in `.github/workflows/ci.yml`:
1. Sets up Python `3.12` with `pip` caching.
2. Installs dependencies and `ruff`.
3. Runs `ruff check .` and `ruff format --check .` (fail-fast quality gate).
4. Runs `python -m pytest` to verify preprocessing behavior.

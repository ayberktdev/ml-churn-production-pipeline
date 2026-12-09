# ML Churn Production Pipeline

An end-to-end, production-oriented Machine Learning pipeline for predicting customer churn using the IBM Telco Customer Churn dataset.

## Project Structure

- `.github/workflows/ci.yml` — GitHub Actions CI workflow (lint, format check, and tests on every `push` and `pull_request` to `main`)
- `data/raw/` — Raw dataset files (git-ignored)
- `notebooks/01_eda.ipynb` — Exploratory Data Analysis (data types, class imbalance, target leakage checks)
- `src/config.py` — Central configuration (paths, target column, dropped leakage/ID columns, feature lists, split parameters)
- `src/preprocessing.py` — Data loading, stratified train/test split, and `ColumnTransformer` preprocessing pipeline
- `src/train.py` — Unified training pipeline (`baseline_logreg`, `xgboost`, `lightgbm`), MLflow experiment tracking, and Model Registry registration
- `tests/test_preprocessing.py` — Isolated `pytest` suite using synthetic fixtures (null imputation, shape consistency, unknown category handling)
- `tests/test_training.py` — Synthetic smoke test for end-to-end training and metric evaluation
- `pyproject.toml` — `ruff` lint and formatting configuration
- `requirements.txt` — Project dependencies

## Key Engineering Decisions

- **Preventing Data Leakage:** `train_test_split(..., stratify=y)` is called *before* any imputation or scaling. `.fit_transform()` is only called on `X_train`; `X_test` and unseen inference data only see `.transform()`.
- **Handling Dirty Numeric Columns:** `Total Charges` contains whitespace strings for new customers and is parsed with `pd.to_numeric(..., errors="coerce")` so `SimpleImputer(strategy="median")` can handle missing values safely.
- **Resilient Encoding:** `OneHotEncoder(handle_unknown="ignore", sparse_output=False)` ensures unseen categories in production do not crash the pipeline.
- **CI-Ready Unit Tests:** Tests use synthetic `@pytest.fixture` DataFrames rather than local CSV files, keeping CI fast, deterministic, and independent of git-ignored data.

## Model Comparison & Selection

All models are wrapped in a unified `Pipeline(preprocessor, classifier)` and evaluated on the stratified 20% test split (`~26.5%` churn rate). Class imbalance is handled via `class_weight="balanced"` (Logistic Regression) and `scale_pos_weight` (XGBoost / LightGBM).

| Model | PR-AUC | ROC-AUC | F1 | Precision | Recall |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `baseline_logreg` | 0.6419 | 0.8480 | 0.6173 | 0.5105 | 0.7807 |
| **`xgboost` (Registered)** | **0.6657** | **0.8534** | 0.6299 | 0.5220 | 0.7941 |
| `lightgbm` | 0.6654 | 0.8514 | **0.6314** | **0.5228** | **0.7968** |

**Why PR-AUC?** Because the dataset is imbalanced (`73.5%` non-churn vs. `26.5%` churn), PR-AUC is a stricter indicator of minority-class (`Churn=1`) ranking quality than ROC-AUC. `xgboost` achieved the highest PR-AUC (`0.6657`) and was registered to the MLflow Model Registry as `churn-prediction-model` (v1).

## Experiment Tracking (MLflow)

Run training and log parameters, metrics, confusion matrices, and models to MLflow:

```bash
python -m src.train
python -m mlflow ui
```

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

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from src.config import CATEGORICAL_COLS, NUMERIC_COLS
from src.train import build_model_pipeline, evaluate_model


@pytest.fixture
def sample_train_test():
    num_data = {col: [1.0, 2.0, np.nan, 4.0] for col in NUMERIC_COLS}
    cat_data = {col: ["A", "B", "A", None] for col in CATEGORICAL_COLS}
    X_train = pd.DataFrame({**num_data, **cat_data})
    y_train = pd.Series([0, 1, 0, 1])
    X_test = X_train.iloc[:2].copy()
    y_test = pd.Series([0, 1])
    return X_train, X_test, y_train, y_test


def test_training_pipeline_smoke(sample_train_test):
    X_train, X_test, y_train, y_test = sample_train_test
    pipeline = build_model_pipeline(LogisticRegression(max_iter=200))
    pipeline.fit(X_train, y_train)
    metrics = evaluate_model(pipeline, X_test, y_test)

    expected_keys = {"pr_auc", "roc_auc", "f1", "precision", "recall"}
    assert expected_keys.issubset(metrics.keys())
    for key in expected_keys:
        assert 0.0 <= metrics[key] <= 1.0

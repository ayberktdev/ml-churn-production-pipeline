import numpy as np
import pandas as pd
import pytest

from src.config import CATEGORICAL_COLS, NUMERIC_COLS
from src.preprocessing import build_preprocessor


@pytest.fixture
def sample_data():
    num_data = {col: [1.0, 2.0, np.nan, 4.0] for col in NUMERIC_COLS}
    cat_data = {col: ["A", "B", "A", None] for col in CATEGORICAL_COLS}
    X_train = pd.DataFrame({**num_data, **cat_data})
    X_test = X_train.iloc[:2].copy()
    return X_train, X_test


def test_preprocessor_output_and_no_nulls(sample_data):
    X_train, X_test = sample_data
    preprocessor = build_preprocessor(NUMERIC_COLS, CATEGORICAL_COLS)
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)
    assert X_train_processed.shape[0] == X_train.shape[0]
    assert X_test_processed.shape[0] == X_test.shape[0]
    assert X_train_processed.shape[1] == X_test_processed.shape[1]
    assert not np.isnan(X_train_processed).any()
    assert not np.isnan(X_test_processed).any()


def test_unknown_category_does_not_crash(sample_data):
    X_train, X_test = sample_data
    preprocessor = build_preprocessor(NUMERIC_COLS, CATEGORICAL_COLS)
    preprocessor.fit(X_train)
    sample = X_test.iloc[:1].copy()
    sample["Contract"] = "Unknown-Plan"
    transformed = preprocessor.transform(sample)
    assert transformed.shape[0] == 1

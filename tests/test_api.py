import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.linear_model import LogisticRegression

from src.api.main import app
from src.config import CATEGORICAL_COLS, NUMERIC_COLS
from src.train import build_model_pipeline

VALID_PAYLOAD = {
    "Tenure Months": 12,
    "Monthly Charges": 65.5,
    "Total Charges": 780.0,
    "Latitude": 34.05,
    "Longitude": -118.24,
    "Gender": "Male",
    "Senior Citizen": "No",
    "Partner": "Yes",
    "Dependents": "No",
    "Phone Service": "Yes",
    "Multiple Lines": "No",
    "Internet Service": "Fiber optic",
    "Online Security": "No",
    "Online Backup": "Yes",
    "Device Protection": "No",
    "Tech Support": "No",
    "Streaming TV": "Yes",
    "Streaming Movies": "No",
    "Contract": "Month-to-month",
    "Paperless Billing": "Yes",
    "Payment Method": "Electronic check",
}


@pytest.fixture
def client():
    num_data = {col: [1.0, 2.0, np.nan, 4.0] for col in NUMERIC_COLS}
    cat_data = {col: ["A", "B", "A", None] for col in CATEGORICAL_COLS}
    X_train = pd.DataFrame({**num_data, **cat_data})
    y_train = pd.Series([0, 1, 0, 1])

    pipeline = build_model_pipeline(LogisticRegression(max_iter=200))
    pipeline.fit(X_train, y_train)

    with TestClient(app) as test_client:
        app.state.model = pipeline
        yield test_client


def test_health_check(client):
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json()["model_loaded"] is True


def test_predict_valid(client):
    res = client.post("/predict", json=VALID_PAYLOAD)
    assert res.status_code == 200
    body = res.json()
    assert 0.0 <= body["churn_probability"] <= 1.0
    assert body["churn_prediction"] in (0, 1)


def test_predict_invalid_negative_tenure(client):
    bad_payload = {**VALID_PAYLOAD, "Tenure Months": -5}
    res = client.post("/predict", json=bad_payload)
    assert res.status_code == 422


def test_predict_unknown_category(client):
    unknown_payload = {**VALID_PAYLOAD, "Contract": "Unknown-Plan"}
    res = client.post("/predict", json=unknown_payload)
    assert res.status_code == 200

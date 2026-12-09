import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from src.api.main import app
from src.monitoring.drift import compute_drift_report


def test_drift_detection_with_shifted_data(tmp_path):
    rng = np.random.default_rng(42)
    reference_df = pd.DataFrame(
        {
            "Tenure Months": rng.integers(1, 24, size=50),
            "Monthly Charges": rng.normal(50.0, 5.0, size=50),
            "Contract": ["Month-to-month"] * 50,
        }
    )
    drifted_df = pd.DataFrame(
        {
            "Tenure Months": rng.integers(48, 72, size=50),
            "Monthly Charges": rng.normal(110.0, 5.0, size=50),
            "Contract": ["Two year"] * 50,
        }
    )

    html_path = tmp_path / "drift_report.html"
    summary = compute_drift_report(reference_df, drifted_df, output_html_path=html_path)

    assert summary["drift_detected"] is True
    assert summary["drifted_columns"] >= 1
    assert 0.0 < summary["share_of_drifted_columns"] <= 1.0
    assert html_path.exists()


def test_monitoring_drift_endpoint_insufficient_data():
    with TestClient(app) as client:
        res = client.get("/monitoring/drift")
    assert res.status_code == 200
    assert res.json()["status"] in ("insufficient_data", "ok")

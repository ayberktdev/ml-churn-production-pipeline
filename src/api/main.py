import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import BackgroundTasks, FastAPI, HTTPException

from src.api.schemas import CustomerFeatures, PredictionResponse
from src.monitoring.drift import compute_drift_report

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

MODEL_PATH = Path("models/churn_pipeline.joblib")
THRESHOLD = 0.5
MODEL_VERSION = "1.0.0"

INFERENCE_LOG_PATH = Path("data/monitoring/inference_logs.jsonl")


def log_inference(record: dict):
    INFERENCE_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with INFERENCE_LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


@asynccontextmanager
async def lifespan(app: FastAPI):
    if MODEL_PATH.exists():
        app.state.model = joblib.load(MODEL_PATH)
        logger.info("Model loaded from %s", MODEL_PATH)
    else:
        app.state.model = None
        logger.warning("Model file not found at %s", MODEL_PATH)
    yield
    app.state.model = None


app = FastAPI(title="Churn Prediction API", version=MODEL_VERSION, lifespan=lifespan)


@app.get("/health")
def health_check():
    if app.state.model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return {"status": "ok", "model_loaded": True}


@app.post("/predict", response_model=PredictionResponse)
def predict(customer: CustomerFeatures, background_tasks: BackgroundTasks):
    if app.state.model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    df = pd.DataFrame([customer.model_dump(by_alias=True)])
    proba = float(app.state.model.predict_proba(df)[0, 1])
    prediction = int(proba >= THRESHOLD)

    record = {**customer.model_dump(by_alias=True), "churn_probability": proba}
    background_tasks.add_task(log_inference, record)

    logger.info("Prediction made: proba=%.4f, pred=%d", proba, prediction)
    return PredictionResponse(
        churn_probability=proba,
        churn_prediction=prediction,
        threshold=THRESHOLD,
        model_version=MODEL_VERSION,
    )


REFERENCE_DATA_PATH = Path("data/monitoring/reference_data.csv")
DRIFT_REPORT_PATH = Path("reports/drift_report.html")


@app.get("/monitoring/drift")
def get_drift_status():
    if not INFERENCE_LOG_PATH.exists() or not REFERENCE_DATA_PATH.exists():
        return {
            "status": "insufficient_data",
            "message": "Reference data or inference logs not found yet.",
        }

    current_df = pd.read_json(INFERENCE_LOG_PATH, lines=True)
    if len(current_df) < 5:
        return {
            "status": "insufficient_data",
            "message": f"Need at least 5 inference logs, got {len(current_df)}.",
        }

    reference_df = pd.read_csv(REFERENCE_DATA_PATH)
    summary = compute_drift_report(
        reference_df=reference_df,
        current_df=current_df,
        output_html_path=DRIFT_REPORT_PATH,
    )
    return {"status": "ok", **summary}

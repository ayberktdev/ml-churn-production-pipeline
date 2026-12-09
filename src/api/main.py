import logging
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException

from src.api.schemas import CustomerFeatures, PredictionResponse

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

MODEL_PATH = Path("models/churn_pipeline.joblib")
THRESHOLD = 0.5
MODEL_VERSION = "1.0.0"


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
def predict(customer: CustomerFeatures):
    if app.state.model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    df = pd.DataFrame([customer.model_dump(by_alias=True)])
    proba = float(app.state.model.predict_proba(df)[0, 1])
    prediction = int(proba >= THRESHOLD)

    logger.info("Prediction made: proba=%.4f, pred=%d", proba, prediction)
    return PredictionResponse(
        churn_probability=proba,
        churn_prediction=prediction,
        threshold=THRESHOLD,
        model_version=MODEL_VERSION,
    )

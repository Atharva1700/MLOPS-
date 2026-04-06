"""
serve.py
Zone 3: FastAPI prediction server

Resume connection (Uber):
'Developed RESTful APIs and data processing pipelines using Python'
Same pattern -- endpoint validates input, calls model, returns JSON.
"""

import os
import time
import logging
from contextlib import asynccontextmanager

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from dotenv import load_dotenv

load_dotenv()
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S"
)
logger = logging.getLogger(__name__)

MODEL_PATH = os.getenv("MODEL_PATH", "models/xgboost_churn.pkl")

# Global model variable -- loaded once at startup, stays in memory
_model = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model when server starts. Release when server stops."""
    global _model
    logger.info(f"Loading model from: {MODEL_PATH}")
    _model = joblib.load(MODEL_PATH)
    logger.info(f"Model loaded: {type(_model).__name__}")
    logger.info(f"Features expected: {_model.n_features_in_}")
    yield
    logger.info("Server shutting down.")


app = FastAPI(
    title="Uber Churn Prediction API",
    description="MLOps pipeline serving XGBoost churn model",
    version="1.0.0",
    lifespan=lifespan
)


# ── Input schema -- Pydantic validates every request automatically ────
class CustomerFeatures(BaseModel):
    tenure:               float = Field(..., ge=0,  le=100,
                                        description="Months as customer")
    log_monthly_charges:  float = Field(..., ge=0,
                                        description="Log of monthly charge")
    log_total_charges:    float = Field(..., ge=0,
                                        description="Log of total charges")
    charges_per_tenure:   float = Field(..., ge=0,
                                        description="Total / tenure ratio")
    service_count:        int   = Field(..., ge=0, le=7,
                                        description="Number of active services")
    Partner:              int   = Field(..., ge=0, le=1)
    Dependents:           int   = Field(..., ge=0, le=1)
    PaperlessBilling:     int   = Field(..., ge=0, le=1)


# ── Output schema -- defines the JSON response shape ─────────────────
class PredictionResponse(BaseModel):
    churn_probability: float
    churn_prediction:  int
    risk_tier:         str
    model_version:     str
    inference_ms:      float

# ── Endpoints ────────────────────────────────────────────────────────

@app.get("/health")
def health_check():
    """Liveness probe -- Kubernetes calls this every 30s."""
    return {
        "status": "healthy",
        "model_loaded": _model is not None
    }


@app.get("/model-info")
def model_info():
    """Return metadata about the currently loaded model."""
    if _model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return {
        "model_type":    type(_model).__name__,
        "model_path":    MODEL_PATH,
        "n_features":    int(_model.n_features_in_),
        "api_version":   "1.0.0",
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(features: CustomerFeatures):
    """
    Main prediction endpoint.
    Send customer features as JSON, receive churn probability.
    """
    if _model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    start = time.time()

    # Build input DataFrame from validated Pydantic fields
    feature_dict = features.model_dump()
    input_df     = pd.DataFrame([feature_dict])

    # Align to training feature order -- fill missing cols with 0
    expected = _model.get_booster().feature_names
    for col in expected:
        if col not in input_df.columns:
            input_df[col] = 0
    input_df = input_df[expected].astype(np.float32)

    # Run prediction
    proba   = float(_model.predict_proba(input_df)[0][1])
    pred    = int(proba >= 0.5)
    latency = round((time.time() - start) * 1000, 2)

    # Risk tier based on probability
    if proba >= 0.7:
        risk = "high"
    elif proba >= 0.4:
        risk = "medium"
    else:
        risk = "low"

    logger.info(
        f"Prediction: prob={proba:.4f} pred={pred} "
        f"risk={risk} latency={latency}ms"
    )

    return PredictionResponse(
        churn_probability=round(proba, 4),
        churn_prediction=pred,
        risk_tier=risk,
        model_version="1.0.0",
        inference_ms=latency
    )
"""
FastAPI REST inference endpoint.
Run: uvicorn api.main:app --reload --port 8000
"""

import os, logging
import pandas as pd
from datetime import datetime
from typing import List
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger(__name__)

app = FastAPI(title="FlightSense API", version="1.0.0",
              description="Flight Delay Prediction — REST endpoint")
app.add_middleware(CORSMiddleware, allow_origins=["*"],
                   allow_methods=["*"], allow_headers=["*"])

model = None
metadata = {}


@app.on_event("startup")
def startup():
    global model, metadata
    from models.train import load_saved_model
    model, metadata = load_saved_model()
    if model:
        logger.info("✅ Model loaded")
    else:
        logger.warning("⚠ No model found — run: python run_pipeline.py")


class FlightInput(BaseModel):
    airline:       str   = Field("AA")
    distance:      float = Field(1000, ge=0)
    day_of_week:   int   = Field(3, ge=1, le=7)
    month:         int   = Field(6, ge=1, le=12)
    dep_hour:      int   = Field(14, ge=0, le=23)
    taxi_out:      float = Field(15.0, ge=0)
    carrier_delay: float = Field(0.0, ge=0)
    weather_delay: float = Field(0.0, ge=0)

    class Config:
        json_schema_extra = {"example": {
            "airline": "AA", "distance": 1200, "day_of_week": 3,
            "month": 6, "dep_hour": 14, "taxi_out": 15,
            "carrier_delay": 0, "weather_delay": 0,
        }}


def _predict(inp: FlightInput):
    if model is None:
        raise HTTPException(503, "Model not loaded. Run: python run_pipeline.py")
    from features.engineering import input_to_features
    X    = input_to_features(inp.dict())
    prob = float(model.predict_proba(X)[0][1])
    conf = "High" if abs(prob - 0.5) > 0.3 else "Medium" if abs(prob - 0.5) > 0.1 else "Low"
    return {
        "delay_probability": round(prob, 4),
        "prediction": "Delayed" if prob > 0.5 else "On-Time",
        "confidence": conf,
        "model": metadata.get("model_name", "unknown"),
        "timestamp": datetime.utcnow().isoformat(),
    }


@app.get("/")
def root():
    return {"message": "FlightSense API", "docs": "/docs"}

@app.get("/health")
def health():
    return {"status": "healthy" if model else "degraded",
            "model_loaded": model is not None}

@app.get("/model/info")
def model_info():
    return metadata

@app.post("/predict")
def predict(inp: FlightInput):
    return _predict(inp)

@app.post("/predict/batch")
def predict_batch(inputs: List[FlightInput]):
    if len(inputs) > 1000:
        raise HTTPException(400, "Batch limit: 1000")
    preds = [_predict(i) for i in inputs]
    return {"predictions": preds, "total": len(preds),
            "delayed_count": sum(1 for p in preds if p["prediction"] == "Delayed")}

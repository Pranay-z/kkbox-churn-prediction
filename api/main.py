from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import joblib
import pandas as pd
import os

MODEL_DIR = os.path.join(os.path.dirname(__file__), '..', 'models')

model           = joblib.load(os.path.join(MODEL_DIR, 'xgboost_model.pkl'))
feature_names   = joblib.load(os.path.join(MODEL_DIR, 'feature_names.pkl'))


app = FastAPI(
    title="KKBox Churn Prediction API",
    description="Predicts the probability that a KKBox subscriber will churn",
    version="1.0.0"
)
class CustomerFeatures(BaseModel):
    bd: float = Field(..., description="Customer age")
    gender: int = Field(..., description="Encoded gender")
    tenure_days: float
    num_transactions: float
    avg_plan_days: float
    total_amount_paid: float
    avg_amount_paid: float
    is_auto_renew: int
    ever_cancelled: int
    days_until_expiry: float
    total_listening_days: float
    avg_songs_played: float
    avg_secs_listened: float
    avg_unique_songs: float
    avg_completion_rate: float
    avg_skipped_songs: float
    is_new_customer: int
    is_loyal_customer: int
    engagement_score: float
    is_high_value: int
    expiry_risk: int
    already_expired: int
    cancel_rate: float
    loyal_and_engaged: int
    revenue_per_day: float

    class Config:
        schema_extra = {
            "example": {
                "bd": 28,
                "gender": 1,
                "tenure_days": 450,
                "num_transactions": 12,
                "avg_plan_days": 30,
                "total_amount_paid": 1188,
                "avg_amount_paid": 99,
                "is_auto_renew": 1,
                "ever_cancelled": 0,
                "days_until_expiry": 25,
                "total_listening_days": 200,
                "avg_songs_played": 35,
                "avg_secs_listened": 5400,
                "avg_unique_songs": 28,
                "avg_completion_rate": 0.72,
                "avg_skipped_songs": 5,
                "is_new_customer": 0,
                "is_loyal_customer": 1,
                "engagement_score": 0.65,
                "is_high_value": 1,
                "expiry_risk": 1,
                "already_expired": 0,
                "cancel_rate": 0.0,
                "loyal_and_engaged": 1,
                "revenue_per_day": 5.94
            }
        }

class PredictionResponse(BaseModel):
    churn_probability: float
    risk_level: str
    will_churn: bool
    threshold_used: float

@app.get("/")
def root():
    return {
        "message": "KKBox Churn Prediction API",
        "docs": "/docs",
        "health": "/health"
    }

@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None}

@app.post("/predict", response_model=PredictionResponse)
def predict(customer: CustomerFeatures):
    try:
        # Convert to dataframe in correct column order
        input_dict = customer.dict()
        input_df = pd.DataFrame([input_dict])[feature_names]

        # Predict
        proba = model.predict_proba(input_df)[0][1]
        will_churn = bool(proba >= 0.3)

        if proba >= 0.7:
            risk = "High"
        elif proba >= 0.4:
            risk = "Medium"
        else:
            risk = "Low"

        return PredictionResponse(
            churn_probability=round(float(proba), 4),
            risk_level=risk,
            will_churn=will_churn,
            threshold_used=round(float(0.3), 2)
        )

    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/model-info")
def model_info():
    return {
        "model_type": "XGBoost",
        "n_features": len(feature_names),
        "threshold": round(float(0.3), 2),
        "features": feature_names
    }

# Add this to api/main.py

from typing import List

class BatchPredictionRequest(BaseModel):
    customers: List[CustomerFeatures]

class BatchPredictionResponse(BaseModel):
    predictions: List[PredictionResponse]
    total_customers: int
    high_risk_count: int

@app.post("/predict-batch", response_model=BatchPredictionResponse)
def predict_batch(request: BatchPredictionRequest):
    try:
        rows = [c.dict() for c in request.customers]
        input_df = pd.DataFrame(rows)[feature_names]

        probas = model.predict_proba(input_df)[:, 1]

        predictions = []
        high_risk_count = 0

        for proba in probas:
            will_churn = bool(proba >= 0.3)
            if proba >= 0.7:
                risk = "High"
                high_risk_count += 1
            elif proba >= 0.4:
                risk = "Medium"
            else:
                risk = "Low"

            predictions.append(PredictionResponse(
                churn_probability=round(float(proba), 4),
                risk_level=risk,
                will_churn=will_churn,
                threshold_used=round(float(0.3), 2)
            ))

        return BatchPredictionResponse(
            predictions=predictions,
            total_customers=len(predictions),
            high_risk_count=high_risk_count
        )

    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
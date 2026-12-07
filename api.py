"""FastAPI service: POST /predict -> churn probability + binary prediction. Docs at /docs."""
from typing import Literal, Optional
import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

import features  # noqa: F401  (needed so the pickled pipeline can resolve clean_and_engineer)

artifact = joblib.load("models/churn_model.joblib")
pipeline, THRESHOLD = artifact["pipeline"], artifact["threshold"]

app = FastAPI(title="Customer Churn Prediction API", version="1.0")
YesNo = Literal["Yes", "No"]


class Customer(BaseModel):
    gender: Literal["Male", "Female"]
    SeniorCitizen: Literal[0, 1]
    Partner: YesNo
    Dependents: YesNo
    tenure: int = Field(ge=0, le=100, description="Months with the company")
    PhoneService: YesNo
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: YesNo
    TechSupport: YesNo
    StreamingTV: YesNo
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: YesNo
    PaymentMethod: Literal["Electronic check", "Mailed check", "Bank transfer", "Credit card"]
    MonthlyCharges: float = Field(ge=0)
    TotalCharges: Optional[float] = Field(default=None, ge=0)

    model_config = {"json_schema_extra": {"example": {
        "gender": "Female", "SeniorCitizen": 0, "Partner": "No", "Dependents": "No", "tenure": 3,
        "PhoneService": "Yes", "InternetService": "Fiber optic", "OnlineSecurity": "No", "TechSupport": "No",
        "StreamingTV": "Yes", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check", "MonthlyCharges": 95.5, "TotalCharges": 280.0}}}


class Prediction(BaseModel):
    churn_probability: float
    churn_prediction: int
    threshold: float
    risk_level: Literal["low", "medium", "high"]


@app.get("/health")
def health():
    return {"status": "ok", "model": artifact["model_name"]}


@app.post("/predict", response_model=Prediction)
def predict(customer: Customer):
    proba = float(pipeline.predict_proba(pd.DataFrame([customer.model_dump()]))[0, 1])
    risk = "high" if proba >= 0.6 else "medium" if proba >= THRESHOLD else "low"
    return Prediction(churn_probability=round(proba, 4), churn_prediction=int(proba >= THRESHOLD),
                      threshold=round(THRESHOLD, 2), risk_level=risk)

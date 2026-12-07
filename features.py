"""Cleaning + feature engineering shared by training and the API (raw customer data in, model features out)."""
import numpy as np
import pandas as pd

NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges", "avg_monthly_spend", "charge_ratio", "num_services"]
CATEGORICAL = ["gender", "Partner", "Dependents", "PhoneService", "InternetService", "OnlineSecurity",
               "TechSupport", "StreamingTV", "Contract", "PaperlessBilling", "PaymentMethod", "tenure_group"]
PASSTHROUGH = ["SeniorCitizen"]
SERVICE_COLS = ["PhoneService", "OnlineSecurity", "TechSupport", "StreamingTV"]


def clean_and_engineer(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")   # blanks -> NaN
    df["tenure_group"] = pd.cut(df["tenure"], [-1, 12, 24, 48, 72, np.inf],
                                labels=["0-12", "13-24", "25-48", "49-72", "72+"]).astype(object)
    df["avg_monthly_spend"] = df["TotalCharges"] / df["tenure"].clip(lower=1)
    df["charge_ratio"] = df["MonthlyCharges"] / df["avg_monthly_spend"].replace(0, np.nan)
    df["num_services"] = (df[SERVICE_COLS] == "Yes").sum(axis=1)
    return df[NUMERIC + CATEGORICAL + PASSTHROUGH]

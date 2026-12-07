"""Generate a Telco-style synthetic churn dataset (replace data/churn.csv with the real one if provided)."""
import numpy as np, pandas as pd
rng = np.random.default_rng(42)
n = 5000
df = pd.DataFrame({
    "customerID": [f"C{i:05d}" for i in range(n)],
    "gender": rng.choice(["Male", "Female"], n),
    "SeniorCitizen": rng.binomial(1, .16, n),
    "Partner": rng.choice(["Yes", "No"], n),
    "Dependents": rng.choice(["Yes", "No"], n, p=[.3, .7]),
    "tenure": rng.integers(0, 73, n),
    "PhoneService": rng.choice(["Yes", "No"], n, p=[.9, .1]),
    "InternetService": rng.choice(["DSL", "Fiber optic", "No"], n, p=[.35, .45, .2]),
    "OnlineSecurity": rng.choice(["Yes", "No"], n),
    "TechSupport": rng.choice(["Yes", "No"], n),
    "StreamingTV": rng.choice(["Yes", "No"], n),
    "Contract": rng.choice(["Month-to-month", "One year", "Two year"], n, p=[.55, .25, .2]),
    "PaperlessBilling": rng.choice(["Yes", "No"], n, p=[.6, .4]),
    "PaymentMethod": rng.choice(["Electronic check", "Mailed check", "Bank transfer", "Credit card"], n),
})
base = 20 + 35 * (df.InternetService == "DSL") + 55 * (df.InternetService == "Fiber optic")
df["MonthlyCharges"] = (base + rng.normal(0, 5, n)).round(2)
df["TotalCharges"] = (df.MonthlyCharges * df.tenure * rng.uniform(.9, 1.05, n)).round(2)
z = (-0.5 - 0.04 * df.tenure + 0.015 * (df.MonthlyCharges - 60)
     + 1.2 * (df.Contract == "Month-to-month") - 1.0 * (df.Contract == "Two year")
     + 0.6 * (df.PaymentMethod == "Electronic check") + 0.5 * (df.InternetService == "Fiber optic")
     - 0.4 * (df.TechSupport == "Yes") + 0.3 * df.SeniorCitizen + rng.normal(0, .6, n))
df["Churn"] = np.where(rng.random(n) < 1 / (1 + np.exp(-z)), "Yes", "No")
# real-world messiness: blank TotalCharges (as in the Telco dataset) + random missing values
df["TotalCharges"] = df["TotalCharges"].astype(object)
df.loc[df.tenure == 0, "TotalCharges"] = " "
df.loc[rng.choice(n, 60, replace=False), "MonthlyCharges"] = np.nan
df.loc[rng.choice(n, 60, replace=False), "Contract"] = np.nan
df.to_csv("data/churn.csv", index=False)
print(df.shape, "churn rate:", (df.Churn == "Yes").mean().round(3))

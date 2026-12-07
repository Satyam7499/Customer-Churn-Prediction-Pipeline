from fastapi.testclient import TestClient
from api import app

client = TestClient(app)
RISKY = {"gender": "Female", "SeniorCitizen": 0, "Partner": "No", "Dependents": "No", "tenure": 3,
         "PhoneService": "Yes", "InternetService": "Fiber optic", "OnlineSecurity": "No", "TechSupport": "No",
         "StreamingTV": "Yes", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
         "PaymentMethod": "Electronic check", "MonthlyCharges": 95.5, "TotalCharges": 280.0}
LOYAL = {**RISKY, "tenure": 60, "Contract": "Two year", "InternetService": "DSL", "TechSupport": "Yes",
         "PaymentMethod": "Credit card", "MonthlyCharges": 55.0, "TotalCharges": 3300.0}


def test_health():
    assert client.get("/health").json()["status"] == "ok"


def test_predict_ranges_and_ordering():
    risky, loyal = client.post("/predict", json=RISKY).json(), client.post("/predict", json=LOYAL).json()
    assert 0 <= loyal["churn_probability"] < risky["churn_probability"] <= 1
    assert risky["churn_prediction"] in (0, 1)


def test_missing_total_charges_ok():
    assert client.post("/predict", json={**RISKY, "TotalCharges": None}).status_code == 200


def test_invalid_input_rejected():
    assert client.post("/predict", json={**RISKY, "Contract": "Weekly"}).status_code == 422

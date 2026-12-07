# Customer Churn Prediction Pipeline (Scikit-learn + FastAPI)

## Run
```
pip install -r requirements.txt
python generate_data.py              # synthetic Telco-style data -> data/churn.csv (skip if you have the real CSV)
python train.py                      # train, tune, compare, save models/churn_model.joblib
pytest -q test_api.py                # API tests
uvicorn api:app --reload             # API at http://127.0.0.1:8000  (Swagger docs: /docs)
```
Real dataset: put it at `data/churn.csv` (Telco columns, target `Churn` = Yes/No, with `customerID`).

## Pipeline
| Step | Details |
|---|---|
| Cleaning | `TotalCharges` blanks -> NaN; median imputation (numeric), most-frequent imputation (categorical) |
| Encoding | One-hot (`handle_unknown="ignore"`) |
| Feature engineering (`features.py`) | `tenure_group`, `avg_monthly_spend`, `charge_ratio` (monthly / avg spend), `num_services` |
| Scaling | `StandardScaler` on numeric features |
| Models | Logistic Regression, Random Forest, Gradient Boosting |
| Tuning | `GridSearchCV`, 5-fold stratified CV, scoring = AUC-ROC |
| Evaluation | AUC-ROC, average precision (PR), F1, expected profit (`outputs/metrics.json`, `outputs/model_comparison.png`) |

All preprocessing lives inside one sklearn `Pipeline`, so the API receives raw customer data and training/serving stay identical (no leakage, no train-serve skew).

## Model selection by business impact
Accuracy alone is misleading for imbalanced churn. Assumptions: retention offer costs 20, customer value 500, 30% of contacted churners are saved. So a true positive earns 0.3x500-20 = 130, a false positive costs 20. For each model the decision threshold is picked on out-of-fold training predictions to maximise expected profit, then evaluated on the held-out test set. The model with the highest test profit is deployed (here: logistic regression, also best AUC; simple, fast and interpretable). Change `OFFER_COST / CUSTOMER_VALUE / SAVE_RATE` in `train.py` for other business settings.

## API
`POST /predict` with customer JSON (see example in `/docs`):
```
{"churn_probability": 0.78, "churn_prediction": 1, "threshold": 0.17, "risk_level": "high"}
```
`GET /health` returns service status and the model in use. Invalid input returns HTTP 422.

## Notes
Dataset is synthetic (no internet in the build environment), so metrics are indicative; retrain on the real data for real numbers.

"""Train, tune and compare churn models; pick the best by business impact; save the pipeline."""
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve, roc_auc_score, roc_curve
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from features import CATEGORICAL, NUMERIC, PASSTHROUGH, clean_and_engineer

SEED = 42
# Business assumptions: contact cost, customer lifetime value, probability a contacted churner is saved
OFFER_COST, CUSTOMER_VALUE, SAVE_RATE = 20, 500, 0.30

MODELS = {
    "logistic_regression": (LogisticRegression(max_iter=2000), {"clf__C": [0.01, 0.1, 1, 10]}),
    "random_forest": (RandomForestClassifier(random_state=SEED, n_jobs=-1),
                      {"clf__n_estimators": [200, 400], "clf__max_depth": [6, 10, None],
                       "clf__min_samples_leaf": [5, 20]}),
    "gradient_boosting": (GradientBoostingClassifier(random_state=SEED),
                          {"clf__n_estimators": [100, 200], "clf__learning_rate": [0.05, 0.1],
                           "clf__max_depth": [2, 3]}),
}


def build_pipeline(clf):
    preprocess = ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), NUMERIC),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore"))]), CATEGORICAL),
        ("pass", "passthrough", PASSTHROUGH),
    ])
    return Pipeline([("features", FunctionTransformer(clean_and_engineer)),
                     ("prep", preprocess), ("clf", clf)])


def expected_profit(y_true, y_pred):
    tp = ((y_pred == 1) & (y_true == 1)).sum(); fp = ((y_pred == 1) & (y_true == 0)).sum()
    return tp * (SAVE_RATE * CUSTOMER_VALUE - OFFER_COST) - fp * OFFER_COST


def best_threshold(y_true, proba):
    thresholds = np.linspace(0.05, 0.95, 91)
    profits = [expected_profit(y_true, (proba >= t).astype(int)) for t in thresholds]
    return float(thresholds[int(np.argmax(profits))])


def main():
    df = pd.read_csv("data/churn.csv")
    y = (df.pop("Churn") == "Yes").astype(int).values
    X = df.drop(columns="customerID")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)

    results, fitted = [], {}
    for name, (clf, grid) in MODELS.items():
        search = GridSearchCV(build_pipeline(clf), grid, scoring="roc_auc", cv=cv, n_jobs=-1).fit(X_train, y_train)
        oof = cross_val_predict(search.best_estimator_, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
        thr = best_threshold(y_train, oof)                      # threshold chosen on train (out-of-fold) only
        proba = search.predict_proba(X_test)[:, 1]
        pred = (proba >= thr).astype(int)
        results.append({"model": name, "cv_auc": round(search.best_score_, 4),
                        "test_auc": round(roc_auc_score(y_test, proba), 4),
                        "test_avg_precision": round(average_precision_score(y_test, proba), 4),
                        "threshold": round(thr, 2), "test_f1": round(f1_score(y_test, pred), 4),
                        "test_profit": int(expected_profit(y_test, pred)),
                        "best_params": {k.replace("clf__", ""): v for k, v in search.best_params_.items()}})
        fitted[name] = (search.best_estimator_, thr, proba)
        print(results[-1])

    best = max(results, key=lambda r: r["test_profit"])          # business impact decides
    model, thr, _ = fitted[best["model"]]
    joblib.dump({"pipeline": model, "threshold": thr, "model_name": best["model"]}, "models/churn_model.joblib")
    json.dump({"results": results, "selected": best["model"]}, open("outputs/metrics.json", "w"), indent=2)
    print("Selected:", best["model"])

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for name, (_, _, proba) in fitted.items():
        fpr, tpr, _ = roc_curve(y_test, proba); p, r, _ = precision_recall_curve(y_test, proba)
        ax[0].plot(fpr, tpr, label=name); ax[1].plot(r, p, label=name)
    ax[0].plot([0, 1], [0, 1], "k--"); ax[0].set(title="ROC", xlabel="FPR", ylabel="TPR")
    ax[1].set(title="Precision-Recall", xlabel="Recall", ylabel="Precision"); ax[0].legend()
    plt.tight_layout(); plt.savefig("outputs/model_comparison.png", dpi=150)


if __name__ == "__main__":
    main()

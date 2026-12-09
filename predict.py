"""Score sample telecom customers using the saved churn prediction model."""
from __future__ import annotations

import joblib
import pandas as pd

from src.config import MODEL_PATH


def score_customers(records: list[dict]) -> pd.DataFrame:
    bundle = joblib.load(MODEL_PATH)
    est = bundle["model"]
    features = bundle["features"]
    model_name = bundle["model_name"]

    df = pd.DataFrame(records).fillna(0)
    ids = df.pop("customerID")
    X = pd.DataFrame(0, index=df.index, columns=features)
    for col in df.columns:
        if col in X.columns:
            X[col] = df[col].values

    probs = est.predict_proba(X)[:, 1]
    preds = ["Churn" if p >= 0.5 else "Stay" for p in probs]
    return pd.DataFrame(
        {
            "customerID": ids,
            "churn_probability": probs.round(4),
            "prediction": preds,
            "model": model_name,
        }
    )


if __name__ == "__main__":
    demo = [
        {
            "customerID": "DEMO-HIGH-RISK",
            "tenure": 2,
            "MonthlyCharges": 95.0,
            "TotalCharges": 190.0,
            "PaperlessBilling": 1,
            "Contract_Month-to-month": 1,
            "InternetService_Fiber_optic": 1,
            "OnlineSecurity_No": 1,
            "TechSupport_No": 1,
            "PaymentMethod_Electronic_check": 1,
        },
        {
            "customerID": "DEMO-LOW-RISK",
            "tenure": 65,
            "MonthlyCharges": 55.0,
            "TotalCharges": 3575.0,
            "Partner": 1,
            "Dependents": 1,
            "Contract_Two_year": 1,
            "InternetService_DSL": 1,
            "OnlineSecurity_Yes": 1,
            "TechSupport_Yes": 1,
            "PaymentMethod_Bank_transfer_(automatic)": 1,
        },
    ]
    print(score_customers(demo).to_string(index=False))

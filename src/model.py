"""Churn prediction model comparison (5-fold CV + 20% hold-out test set)."""
from __future__ import annotations

from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import MODEL_PATH, ensure_dirs, relpath


def train_and_evaluate(encoded_df: pd.DataFrame, run_dir: Path) -> dict:
    ensure_dirs()
    run_dir.mkdir(parents=True, exist_ok=True)

    feature_cols = [c for c in encoded_df.columns if c != "Churn_flag"]
    X = encoded_df[feature_cols]
    y = encoded_df["Churn_flag"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )

    models = {
        "gradient_boosting": GradientBoostingClassifier(random_state=42),
        "logistic_regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
            ]
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=200, min_samples_leaf=3, class_weight="balanced", random_state=42, n_jobs=-1
        ),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    rows = []
    fitted = {}
    roc_data = {}

    for name, est in models.items():
        cv_scores = cross_val_score(est, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)
        est.fit(X_train, y_train)
        probs = est.predict_proba(X_test)[:, 1]
        preds = est.predict(X_test)
        fitted[name] = (est, preds, probs)
        roc_data[name] = (roc_curve(y_test, probs), float(roc_auc_score(y_test, probs)))
        rows.append(
            {
                "model": name,
                "cv_roc_auc_mean": round(float(cv_scores.mean()), 4),
                "cv_roc_auc_std": round(float(cv_scores.std()), 4),
                "test_accuracy": round(float(accuracy_score(y_test, preds)), 4),
                "test_precision": round(float(precision_score(y_test, preds)), 4),
                "test_recall": round(float(recall_score(y_test, preds)), 4),
                "test_f1": round(float(f1_score(y_test, preds)), 4),
                "test_roc_auc": round(float(roc_auc_score(y_test, probs)), 4),
            }
        )

    metrics_df = pd.DataFrame(rows).sort_values("cv_roc_auc_mean", ascending=False).reset_index(drop=True)
    best_name = str(metrics_df.iloc[0]["model"])
    best_est, best_preds, _ = fitted[best_name]

    joblib.dump({"model": best_est, "model_name": best_name, "features": feature_cols}, MODEL_PATH)

    # Save ROC curve chart
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, ((fpr, tpr, _), auc_val) in roc_data.items():
        ax.plot(fpr, tpr, label=f"{name} (AUC = {auc_val:.2f})")
    ax.plot([0, 1], [0, 1], "k--", linewidth=1)
    ax.set_xlabel("False Positive Rate (Positive label: 1)")
    ax.set_ylabel("True Positive Rate (Positive label: 1)")
    ax.set_title("ROC curves (test set)")
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(run_dir / "model_01_roc_curves.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Save confusion matrix chart
    cm = confusion_matrix(y_test, best_preds)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Stay", "Churn"])
    disp.plot(cmap="Blues", ax=ax)
    ax.set_title(f"Confusion matrix - {best_name}")
    plt.tight_layout()
    plt.savefig(run_dir / "model_02_confusion_matrix.png", dpi=150, bbox_inches="tight")
    plt.close()

    best_row = metrics_df.iloc[0].to_dict()
    return {
        "metrics_df": metrics_df,
        "best_model": best_name,
        "cv_roc_auc_mean": float(best_row["cv_roc_auc_mean"]),
        "test_roc_auc": float(best_row["test_roc_auc"]),
        "test_recall": float(best_row["test_recall"]),
        "test_f1": float(best_row["test_f1"]),
        "model_path": relpath(MODEL_PATH),
        "model_charts": ["model_01_roc_curves.png", "model_02_confusion_matrix.png"],
    }

"""Exploratory data analysis: binning, encoding, correlations, feature importance, and charts."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import chi2_contingency, pointbiserialr
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif

from src.preprocess import NUMERIC_COLS

BINARY_YES_NO_COLS = ["SeniorCitizen", "Partner", "Dependents", "PhoneService", "PaperlessBilling"]
MULTI_CLASS_COLS = [
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaymentMethod",
]


def _save_fig(path: Path) -> str:
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    return path.name


def _cramers_v(x: pd.Series, y: pd.Series) -> tuple[float, float]:
    table = pd.crosstab(x, y)
    chi2, p_val, _, _ = chi2_contingency(table)
    n = table.to_numpy().sum()
    r, k = table.shape
    denom = n * (min(r, k) - 1)
    v = float(np.sqrt(chi2 / denom)) if denom > 0 else 0.0
    return round(v, 4), float(p_val)


def run_eda(clean_df: pd.DataFrame, run_dir: Path) -> tuple[pd.DataFrame, dict]:
    run_dir.mkdir(parents=True, exist_ok=True)
    df = clean_df.copy()
    df["Churn_flag"] = (df["Churn"] == "Yes").astype(int)

    # 1. Binning
    df["tenure_group"] = pd.cut(
        df["tenure"],
        bins=[-1, 12, 24, 48, 60, 72],
        labels=["0-12m", "13-24m", "25-48m", "49-60m", "61-72m"],
    )
    df["charges_band"] = pd.qcut(
        df["MonthlyCharges"], q=4, labels=["Low", "Medium", "High", "Very High"]
    )

    tenure_bin_df = (
        df.groupby("tenure_group", observed=False)["Churn_flag"]
        .agg(customers="count", churned="sum")
        .assign(churn_rate_pct=lambda d: (d["churned"] / d["customers"] * 100).round(2))
        .reset_index()
    )
    charges_bin_df = (
        df.groupby("charges_band", observed=False)["Churn_flag"]
        .agg(customers="count", churned="sum")
        .assign(churn_rate_pct=lambda d: (d["churned"] / d["customers"] * 100).round(2))
        .reset_index()
    )

    # 2. Encoding (21 raw -> 40 numeric features + Churn_flag = 41 columns)
    enc = df.drop(columns=["customerID", "Churn", "tenure_group", "charges_band"]).copy()
    enc["gender"] = (enc["gender"] == "Male").astype(int)
    for col in BINARY_YES_NO_COLS:
        enc[col] = (enc[col] == "Yes").astype(int)
    enc = pd.get_dummies(enc, columns=MULTI_CLASS_COLS, dtype=int)
    enc.columns = [c.replace(" ", "_") for c in enc.columns]

    # Reorder so Churn_flag is last
    feature_cols = [c for c in enc.columns if c != "Churn_flag"]
    encoded_df = enc[feature_cols + ["Churn_flag"]]

    # 3. Correlations
    pearson_df = df[NUMERIC_COLS + ["Churn_flag"]].corr().round(4)

    pb_rows = []
    for col in NUMERIC_COLS:
        r, p = pointbiserialr(df["Churn_flag"], df[col])
        pb_rows.append({"feature": col, "point_biserial_r": round(float(r), 4), "p_value": f"{p:.2e}"})
    point_biserial_df = pd.DataFrame(pb_rows).sort_values(
        by="point_biserial_r", key=lambda s: s.abs(), ascending=False
    ).reset_index(drop=True)

    cat_for_v = [
        "Contract", "tenure_group", "OnlineSecurity", "TechSupport", "InternetService",
        "PaymentMethod", "OnlineBackup", "DeviceProtection", "StreamingMovies",
        "StreamingTV", "charges_band", "PaperlessBilling", "Dependents",
        "SeniorCitizen", "Partner", "MultipleLines", "PhoneService", "gender",
    ]
    cv_rows = []
    for col in cat_for_v:
        v, p = _cramers_v(df[col], df["Churn"])
        cv_rows.append({"feature": col, "cramers_v": v, "chi2_p_value": f"{p:.2e}"})
    cramers_df = pd.DataFrame(cv_rows).sort_values("cramers_v", ascending=False).reset_index(drop=True)

    # Top encoded correlations with Churn_flag
    corr_series = encoded_df[feature_cols].corrwith(encoded_df["Churn_flag"])
    top_corr_df = (
        pd.DataFrame({"feature": corr_series.index, "corr_with_churn": corr_series.values.round(4)})
        .sort_values("corr_with_churn", key=lambda s: s.abs(), ascending=False)
        .head(12)
        .reset_index(drop=True)
    )

    # 4. Feature Importance (RandomForest + Mutual Information)
    X = encoded_df[feature_cols]
    y = encoded_df["Churn_flag"]
    rf = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42, n_jobs=-1)
    rf.fit(X, y)
    mi = mutual_info_classif(X, y, random_state=42)
    fi_df = (
        pd.DataFrame(
            {
                "feature": feature_cols,
                "rf_importance": np.round(rf.feature_importances_, 4),
                "mutual_info": np.round(mi, 4),
            }
        )
        .sort_values("rf_importance", ascending=False)
        .head(15)
        .reset_index(drop=True)
    )

    # 5. Charts (9 EDA charts)
    sns.set_theme(style="whitegrid")
    charts: list[str] = []

    # uni_01_churn_distribution.png
    fig, ax = plt.subplots(figsize=(5.5, 4))
    counts = df["Churn"].value_counts()
    sns.barplot(x=counts.index, y=counts.values, hue=counts.index, palette="deep", legend=False, ax=ax)
    for idx, val in enumerate(counts.values):
        ax.text(idx, val + 60, f"{val} ({val/len(df)*100:.1f}%)", ha="center", fontsize=9)
    ax.set_title("Target distribution: Churn")
    ax.set_ylabel("Customers")
    charts.append(_save_fig(run_dir / "uni_01_churn_distribution.png"))

    # uni_02_numeric_histograms.png
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    for ax, col in zip(axes, NUMERIC_COLS):
        sns.histplot(df[col], kde=True, ax=ax, color="#4C72B0")
        ax.set_title(f"Distribution of {col}")
    charts.append(_save_fig(run_dir / "uni_02_numeric_histograms.png"))

    # uni_03_categorical_counts.png
    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    for ax, col in zip(axes.flat, ["Contract", "InternetService", "PaymentMethod", "tenure_group"]):
        order = df[col].value_counts().index
        sns.countplot(y=df[col], order=order, ax=ax, color="#55A868")
        ax.set_title(f"Customer count by {col}")
    charts.append(_save_fig(run_dir / "uni_03_categorical_counts.png"))

    # bi_01_numeric_vs_churn_boxplots.png
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, col in zip(axes, NUMERIC_COLS):
        sns.boxplot(data=df, x="Churn", y=col, hue="Churn", legend=False, ax=ax)
        ax.set_title(f"{col} by Churn")
    charts.append(_save_fig(run_dir / "bi_01_numeric_vs_churn_boxplots.png"))

    # bi_02_churn_rate_by_category.png
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.5))
    cat_panels = ["Contract", "InternetService", "PaymentMethod", "tenure_group", "charges_band", "TechSupport"]
    for ax, col in zip(axes.flat, cat_panels):
        rates = df.groupby(col, observed=False)["Churn_flag"].mean().mul(100).sort_values(ascending=False)
        sns.barplot(x=rates.values, y=rates.index.astype(str), ax=ax, color="#C4795B")
        ax.set_xlabel("Churn rate %")
        ax.set_title(f"Churn rate (%) by {col}")
    charts.append(_save_fig(run_dir / "bi_02_churn_rate_by_category.png"))

    # bi_03_tenure_vs_charges_scatter.png
    fig, ax = plt.subplots(figsize=(7.5, 5))
    sns.scatterplot(data=df, x="tenure", y="MonthlyCharges", hue="Churn", alpha=0.45, s=18, ax=ax)
    ax.set_title("Tenure vs Monthly Charges, coloured by Churn")
    charts.append(_save_fig(run_dir / "bi_03_tenure_vs_charges_scatter.png"))

    # bi_04_numeric_correlation_heatmap.png
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(pearson_df, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, ax=ax)
    ax.set_title("Pearson correlation (numeric + churn flag)")
    charts.append(_save_fig(run_dir / "bi_04_numeric_correlation_heatmap.png"))

    # bi_05_cramers_v.png
    fig, ax = plt.subplots(figsize=(8, 5.5))
    sns.barplot(data=cramers_df, x="cramers_v", y="feature", color="#8172B3", ax=ax)
    ax.set_title("Categorical association with Churn (Cramer's V)")
    charts.append(_save_fig(run_dir / "bi_05_cramers_v.png"))

    # fi_01_feature_importance.png
    fig, ax = plt.subplots(figsize=(8, 5.5))
    sns.barplot(data=fi_df, x="rf_importance", y="feature", color="#4C72B0", ax=ax)
    ax.set_title("Top 15 features - Random Forest importance")
    charts.append(_save_fig(run_dir / "fi_01_feature_importance.png"))

    eda_summary = {
        "tenure_bin_df": tenure_bin_df,
        "charges_bin_df": charges_bin_df,
        "encoded_columns": int(encoded_df.shape[1]),
        "pearson_df": pearson_df,
        "point_biserial_df": point_biserial_df,
        "cramers_df": cramers_df,
        "top_corr_df": top_corr_df,
        "fi_df": fi_df,
        "charts": charts,
        "top_categorical_driver": str(cramers_df.iloc[0]["feature"]),
        "top_important_feature": str(fi_df.iloc[0]["feature"]),
    }
    return encoded_df, eda_summary

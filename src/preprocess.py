"""Data pre-processing: type cleaning, summary stats, missing-value imputation, and min-max scaling."""
from __future__ import annotations

import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from src.config import PROCESSED_DIR, ensure_dirs, relpath

NUMERIC_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]


def preprocess(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    ensure_dirs()
    work = df.copy()

    # Convert TotalCharges to numeric (11 blank strings become NaN)
    work["TotalCharges"] = pd.to_numeric(work["TotalCharges"].astype(str).str.strip(), errors="coerce")
    # Map SeniorCitizen 0/1 to No/Yes so it is treated consistently as a categorical flag
    work["SeniorCitizen"] = work["SeniorCitizen"].map({0: "No", 1: "Yes", "No": "No", "Yes": "Yes"})

    # Data types table
    dtypes_rows = []
    for col in work.columns:
        dtype_name = "str" if work[col].dtype == "object" or str(work[col].dtype).startswith("string") else str(work[col].dtype)
        example = work[col].dropna().iloc[0] if not work[col].dropna().empty else ""
        dtypes_rows.append(
            {
                "column": col,
                "dtype": dtype_name,
                "unique_values": int(work[col].nunique(dropna=True)),
                "example": str(example),
            }
        )
    dtypes_df = pd.DataFrame(dtypes_rows)

    # Numeric summary statistics (before imputation)
    num_rows = []
    for col in NUMERIC_COLS:
        s = work[col].dropna()
        num_rows.append(
            {
                "feature": col,
                "count": int(s.count()),
                "mean": round(float(s.mean()), 3),
                "std": round(float(s.std()), 3),
                "min": round(float(s.min()), 3),
                "25%": round(float(s.quantile(0.25)), 3),
                "50%": round(float(s.quantile(0.50)), 3),
                "75%": round(float(s.quantile(0.75)), 3),
                "max": round(float(s.max()), 3),
                "skew": round(float(s.skew()), 3),
                "kurtosis": round(float(s.kurtosis()), 3),
            }
        )
    numeric_stats_df = pd.DataFrame(num_rows)

    # Categorical summary statistics
    cat_cols = [c for c in work.columns if c not in NUMERIC_COLS and c != "customerID"]
    cat_rows = []
    for col in cat_cols:
        vc = work[col].value_counts(dropna=True)
        top_val = str(vc.index[0])
        top_freq = int(vc.iloc[0])
        cat_rows.append(
            {
                "feature": col,
                "unique": int(work[col].nunique(dropna=True)),
                "top": top_val,
                "top_freq": top_freq,
                "top_pct": round(top_freq / len(work) * 100, 2),
            }
        )
    categorical_stats_df = pd.DataFrame(cat_rows)

    # Missing values before imputation
    missing_rows = []
    for col in work.columns:
        cnt = int(work[col].isna().sum())
        missing_rows.append(
            {
                "column": col,
                "missing_count": cnt,
                "missing_pct": round(cnt / len(work) * 100, 3),
            }
        )
    missing_df = pd.DataFrame(missing_rows).sort_values(
        by=["missing_count", "column"], ascending=[False, True]
    ).reset_index(drop=True)
    missing_before_total = int(work.isna().sum().sum())

    # Median imputation for numeric columns
    imputation_applied = {}
    for col in NUMERIC_COLS:
        n_miss = int(work[col].isna().sum())
        if n_miss > 0:
            med = float(work[col].median())
            work[col] = work[col].fillna(med)
            imputation_applied[col] = {
                "strategy": "median",
                "fill_value": round(med, 3),
                "rows_filled": n_miss,
            }

    # Mode imputation for any missing categoricals (defensive)
    for col in cat_cols:
        n_miss = int(work[col].isna().sum())
        if n_miss > 0:
            mode_val = work[col].mode().iloc[0]
            work[col] = work[col].fillna(mode_val)
            imputation_applied[col] = {
                "strategy": "most_frequent",
                "fill_value": str(mode_val),
                "rows_filled": n_miss,
            }

    missing_after_total = int(work.isna().sum().sum())

    # Min-max normalisation to [0, 1]
    scaler = MinMaxScaler()
    normalized = work.copy()
    normalized[NUMERIC_COLS] = scaler.fit_transform(work[NUMERIC_COLS])

    norm_rows = []
    for col in NUMERIC_COLS:
        norm_rows.append(
            {
                "feature": col,
                "orig_min": round(float(work[col].min()), 4),
                "orig_max": round(float(work[col].max()), 4),
                "orig_mean": round(float(work[col].mean()), 4),
                "scaled_min": round(float(normalized[col].min()), 4),
                "scaled_max": round(float(normalized[col].max()), 4),
                "scaled_mean": round(float(normalized[col].mean()), 4),
            }
        )
    normalization_df = pd.DataFrame(norm_rows)

    # Save cleaned and normalized datasets
    cleaned_path = PROCESSED_DIR / "telco_churn_cleaned.csv"
    normalized_path = PROCESSED_DIR / "telco_churn_normalized.csv"
    work.to_csv(cleaned_path, index=False)
    normalized.to_csv(normalized_path, index=False)

    prep_info = {
        "dtypes_df": dtypes_df,
        "numeric_stats_df": numeric_stats_df,
        "categorical_stats_df": categorical_stats_df,
        "missing_df": missing_df,
        "missing_before_total": missing_before_total,
        "missing_after_total": missing_after_total,
        "imputation_applied": imputation_applied,
        "normalization_df": normalization_df,
        "processed_dir": relpath(PROCESSED_DIR),
    }
    return work, prep_info

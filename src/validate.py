"""Schema and data quality validation checks."""
from __future__ import annotations

import pandas as pd

from src.config import EXPECTED_COLUMNS


def validate(df: pd.DataFrame) -> dict:
    missing_cols = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing expected columns: {missing_cols}")
    if len(df) < 1000:
        raise ValueError(f"Insufficient rows: {len(df)} < 1000")
    target_values = set(df["Churn"].dropna().unique())
    if not target_values.issubset({"Yes", "No"}):
        raise ValueError(f"Unexpected Churn values: {target_values}")
    duplicate_ids = int(df["customerID"].duplicated().sum())
    if duplicate_ids > 0:
        raise ValueError(f"Found {duplicate_ids} duplicate customerIDs")

    churn_rate_pct = round(float((df["Churn"] == "Yes").mean() * 100), 2)
    return {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "duplicate_ids": duplicate_ids,
        "churn_rate_pct": churn_rate_pct,
    }

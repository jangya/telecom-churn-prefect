"""Prefect 3 DataOps pipeline for Telecom Customer Churn Prediction."""
from __future__ import annotations

import json
import logging
from logging.handlers import RotatingFileHandler
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from prefect import flow, get_run_logger, task
from prefect.artifacts import create_markdown_artifact, create_table_artifact
from prefect.cache_policies import NO_CACHE
from prefect.runtime import flow_run

from src import eda, ingest, model, preprocess, validate
from src.config import (
    DATA_URL,
    FLOW_NAME,
    LOG_FILE_PATH,
    OUTPUTS_DIR,
    RUN_HISTORY_PATH,
    ensure_dirs,
    relpath,
)


def _get_file_logger() -> logging.Logger:
    ensure_dirs()
    logger = logging.getLogger("telecom_churn_file")
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        logger.propagate = False
        handler = RotatingFileHandler(LOG_FILE_PATH, maxBytes=2_000_000, backupCount=3)
        handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
        logger.addHandler(handler)
    return logger


def _log_both(prefect_log, msg: str) -> None:
    prefect_log.info(msg)
    _get_file_logger().info(msg)


@task(name="ingest-data", retries=2, retry_delay_seconds=10, cache_policy=NO_CACHE)
def ingest_task(url: str = DATA_URL) -> pd.DataFrame:
    log = get_run_logger()
    t0 = time.time()
    df, source = ingest.ingest(url)
    _log_both(log, f"Ingested {df.shape[0]} rows x {df.shape[1]} cols from {source} in {time.time() - t0:.2f}s")
    return df


@task(name="validate-data", cache_policy=NO_CACHE)
def validate_task(df: pd.DataFrame) -> dict:
    log = get_run_logger()
    checks = validate.validate(df)
    _log_both(log, f"Validation passed: {checks}")
    return checks


@task(name="preprocess-data", cache_policy=NO_CACHE)
def preprocess_task(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    log = get_run_logger()
    clean_df, prep = preprocess.preprocess(df)

    _log_both(log, "Data types:\n" + prep["dtypes_df"].to_string(index=False))
    _log_both(log, "Numeric summary statistics:\n" + prep["numeric_stats_df"].to_string(index=False))
    _log_both(log, "Categorical summary statistics:\n" + prep["categorical_stats_df"].to_string(index=False))

    only_missing = prep["missing_df"][prep["missing_df"]["missing_count"] > 0]
    _log_both(log, "Missing values BEFORE imputation:\n" + only_missing.to_string(index=False))
    _log_both(log, f"Imputation applied: {prep['imputation_applied']}")
    _log_both(log, f"Missing values AFTER imputation: {prep['missing_after_total']}")
    _log_both(log, "Min-max normalization (before vs after):\n" + prep["normalization_df"].to_string(index=False))
    _log_both(log, f"Saved cleaned + normalized datasets to {prep['processed_dir']}")

    create_table_artifact(
        key="churn-dtypes",
        table=prep["dtypes_df"].to_dict(orient="records"),
        description="Column data types",
    )
    create_table_artifact(
        key="churn-summary-stats",
        table=prep["numeric_stats_df"].to_dict(orient="records"),
        description="Numeric summary statistics",
    )
    create_table_artifact(
        key="churn-missing-values",
        table=prep["missing_df"].to_dict(orient="records"),
        description=f"Missing values before imputation. Imputed: {prep['imputation_applied']}",
    )
    create_table_artifact(
        key="churn-normalization",
        table=prep["normalization_df"].to_dict(orient="records"),
        description="Min-max normalization of numeric features",
    )
    return clean_df, prep


@task(name="exploratory-data-analysis", cache_policy=NO_CACHE)
def eda_task(clean_df: pd.DataFrame, run_dir: Path) -> tuple[pd.DataFrame, dict]:
    log = get_run_logger()
    encoded_df, summary = eda.run_eda(clean_df, run_dir)

    _log_both(log, "Churn rate by binned feature 'tenure_group':\n" + summary["tenure_bin_df"].to_string(index=False))
    _log_both(log, "Churn rate by binned feature 'charges_band':\n" + summary["charges_bin_df"].to_string(index=False))
    _log_both(log, f"Encoding: 21 raw columns -> {summary['encoded_columns']} model-ready numeric columns")
    _log_both(log, "Pearson correlation matrix (numeric):\n" + summary["pearson_df"].to_string())
    _log_both(log, "Numeric vs churn (point-biserial):\n" + summary["point_biserial_df"].to_string(index=False))
    _log_both(log, "Categorical vs churn (Cramer's V):\n" + summary["cramers_df"].to_string(index=False))
    _log_both(log, "Top encoded features correlated with churn:\n" + summary["top_corr_df"].to_string(index=False))
    _log_both(log, "Feature importance (top 15):\n" + summary["fi_df"].to_string(index=False))
    _log_both(log, f"Saved {len(summary['charts'])} charts to {relpath(run_dir)}: {summary['charts']}")

    create_table_artifact(
        key="churn-correlation-with-target",
        table=summary["top_corr_df"].to_dict(orient="records"),
        description="Top encoded features by |correlation| with Churn",
    )
    create_table_artifact(
        key="churn-categorical-association",
        table=summary["cramers_df"].to_dict(orient="records"),
        description="Cramer's V of categorical features vs Churn",
    )
    create_table_artifact(
        key="churn-feature-importance",
        table=summary["fi_df"].to_dict(orient="records"),
        description="Random forest importance + mutual information",
    )
    return encoded_df, summary


@task(name="train-churn-model", cache_policy=NO_CACHE)
def model_task(encoded_df: pd.DataFrame, run_dir: Path) -> dict:
    log = get_run_logger()
    info = model.train_and_evaluate(encoded_df, run_dir)
    _log_both(log, "Model comparison:\n" + info["metrics_df"].to_string(index=False))
    _log_both(
        log,
        f"Best model: {info['best_model']} (CV ROC-AUC {info['cv_roc_auc_mean']:.4f}, "
        f"Test ROC-AUC {info['test_roc_auc']:.4f}) saved to {info['model_path']}",
    )
    create_table_artifact(
        key="churn-model-metrics",
        table=info["metrics_df"].to_dict(orient="records"),
        description="Churn classifiers: 5-fold CV + hold-out test metrics",
    )
    return info


@task(name="publish-run-report", cache_policy=NO_CACHE)
def report_task(
    run_dir: Path,
    checks: dict,
    prep: dict,
    eda_summary: dict,
    model_info: dict | None,
    started_ts: float,
) -> dict:
    log = get_run_logger()
    duration_s = round(time.time() - started_ts, 2)
    run_name = flow_run.get_name() or run_dir.name
    all_charts = eda_summary["charts"] + (model_info["model_charts"] if model_info else [])

    summary = {
        "run_dir": relpath(run_dir),
        "duration_s": duration_s,
        "rows": checks["rows"],
        "columns": checks["columns"],
        "duplicate_ids": checks["duplicate_ids"],
        "churn_rate_pct": checks["churn_rate_pct"],
        "missing_cells_before": prep["missing_before_total"],
        "missing_cells_after": prep["missing_after_total"],
        "eda_charts": len(eda_summary["charts"]),
        "total_charts": len(all_charts),
        "top_categorical_driver": eda_summary["top_categorical_driver"],
        "top_important_feature": eda_summary["top_important_feature"],
        "best_model": model_info["best_model"] if model_info else None,
        "cv_roc_auc_mean": model_info["cv_roc_auc_mean"] if model_info else None,
        "test_roc_auc": model_info["test_roc_auc"] if model_info else None,
        "test_recall": model_info["test_recall"] if model_info else None,
        "test_f1": model_info["test_f1"] if model_info else None,
    }
    (run_dir / "run_summary.json").write_text(json.dumps(summary, indent=2))

    # Append to outputs/run_history.csv
    history_row = pd.DataFrame(
        [
            {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "flow_run": run_name,
                "duration_s": duration_s,
                "rows": checks["rows"],
                "missing_cells_before": prep["missing_before_total"],
                "missing_cells_after": prep["missing_after_total"],
                "best_model": summary["best_model"],
                "test_roc_auc": summary["test_roc_auc"],
            }
        ]
    )
    header = not RUN_HISTORY_PATH.exists()
    history_row.to_csv(RUN_HISTORY_PATH, mode="a", header=header, index=False)

    # Publish markdown artifact
    md_lines = [
        f"# Telecom churn pipeline run `{run_name}`",
        "",
        "| metric | value |",
        "|---|---|",
    ]
    for k, v in summary.items():
        md_lines.append(f"| {k} | {v} |")
    md_lines.extend(["", "**Charts saved locally:**", ""])
    for c in all_charts:
        md_lines.append(f"- `{c}`")

    create_markdown_artifact(
        key="churn-run-report",
        markdown="\n".join(md_lines),
        description="Summary of the latest pipeline run",
    )
    _log_both(log, f"Run summary: {summary}")
    return summary


@task(name="cleanup-old-runs", cache_policy=NO_CACHE)
def cleanup_task(keep: int = 10) -> int:
    log = get_run_logger()
    run_dirs = sorted(
        [p for p in OUTPUTS_DIR.iterdir() if p.is_dir() and p.name.startswith("run_")],
        key=lambda p: p.name,
        reverse=True,
    )
    removed = 0
    for old in run_dirs[keep:]:
        shutil.rmtree(old, ignore_errors=True)
        removed += 1
    _log_both(log, f"Retention: kept {min(len(run_dirs), keep)} run folders, removed {removed}")
    return removed


@flow(name=FLOW_NAME, log_prints=True)
def churn_pipeline(source_url: str = DATA_URL, train_model: bool = True) -> dict:
    ensure_dirs()
    log = get_run_logger()
    started = time.time()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = OUTPUTS_DIR / f"run_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    _log_both(log, f"Pipeline started; outputs -> {relpath(run_dir)}")

    raw = ingest_task(source_url)
    checks = validate_task(raw)
    clean, prep = preprocess_task(raw)
    encoded, eda_summary = eda_task(clean, run_dir)
    model_info = model_task(encoded, run_dir) if train_model else None
    summary = report_task(run_dir, checks, prep, eda_summary, model_info, started)
    cleanup_task()

    _log_both(log, f"Pipeline finished in {time.time() - started:.2f}s")
    return summary


if __name__ == "__main__":
    churn_pipeline()

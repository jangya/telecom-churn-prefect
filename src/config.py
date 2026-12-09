"""Shared paths and constants for the Telecom Customer Churn Prefect pipeline."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)

RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
LOGS_DIR = PROJECT_ROOT / "logs"

RAW_CACHE_PATH = RAW_DIR / "Telco-Customer-Churn.csv"
MODEL_PATH = MODELS_DIR / "churn_model.joblib"
RUN_HISTORY_PATH = OUTPUTS_DIR / "run_history.csv"
LOG_FILE_PATH = LOGS_DIR / "pipeline.log"

FLOW_NAME = "telecom-churn-pipeline"
DEPLOYMENT_NAME = "churn-every-2-min"
CRON_SCHEDULE = "*/2 * * * *"
DEPLOYMENT_TAGS = ["telecom", "churn", "dataops", "assignment-1"]
DEPLOYMENT_VERSION = "1.0.0"

EXPECTED_COLUMNS = [
    "customerID",
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
    "Churn",
]


def ensure_dirs() -> None:
    for d in (RAW_DIR, PROCESSED_DIR, MODELS_DIR, OUTPUTS_DIR, LOGS_DIR):
        d.mkdir(parents=True, exist_ok=True)


def relpath(path: Path) -> str:
    try:
        return str(path.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)

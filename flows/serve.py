"""Serve the Telecom Customer Churn Prefect flow on a 2-minute cron schedule."""
from flows.churn_flow import churn_pipeline
from src.config import CRON_SCHEDULE, DEPLOYMENT_NAME, DEPLOYMENT_TAGS, DEPLOYMENT_VERSION


if __name__ == "__main__":
    churn_pipeline.serve(
        name=DEPLOYMENT_NAME,
        cron=CRON_SCHEDULE,
        tags=DEPLOYMENT_TAGS,
        version=DEPLOYMENT_VERSION,
        description="Runs ingestion, pre-processing, EDA and churn model training every 2 minutes.",
    )

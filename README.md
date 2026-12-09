# Telecom Customer Churn Prediction (AIMLCZG549 — Assignment I, Group 114)

Cloud-orchestrated DataOps pipeline built with **Prefect 3** and **Prefect Cloud**.

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Connect to Prefect Cloud
prefect cloud login -k <PREFECT_API_KEY> -w <account>/<workspace>

# Option 1: Run the pipeline once
PYTHONPATH=. python flows/churn_flow.py

# Option 2: Serve the 2-minute scheduled deployment on Prefect Cloud
PYTHONPATH=. python flows/serve.py

# Score sample customers using the saved model
PYTHONPATH=. python predict.py

# Query 7 application details from the Prefect Cloud REST API
PYTHONPATH=. python api/prefect_api.py

# Run automated positive & negative API tests (200, 401, 404, 422)
PYTHONPATH=. python api/prefect_api.py --test
```

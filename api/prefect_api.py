"""Prefect Cloud REST API client and automated API test suite."""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import requests
from prefect.settings import PREFECT_API_KEY, PREFECT_API_URL

from src.config import DEPLOYMENT_NAME, FLOW_NAME, PROJECT_ROOT

SAMPLES_DIR = PROJECT_ROOT / "api" / "samples"


def get_api_config() -> tuple[str, str]:
    url = os.environ.get("PREFECT_API_URL") or (PREFECT_API_URL.value() or "")
    key = os.environ.get("PREFECT_API_KEY") or (PREFECT_API_KEY.value() or "")
    url = url.rstrip("/")
    if not url:
        raise RuntimeError("PREFECT_API_URL is not configured. Run `prefect cloud login` first.")
    return url, key


def mask_key(key: str) -> str:
    if not key:
        return "(none)"
    if len(key) <= 10:
        return "****"
    return f"{key[:6]}...{key[-4:]}"


class PrefectApiClient:
    def __init__(self) -> None:
        self.base_url, self.api_key = get_api_config()
        self.headers = {"Content-Type": "application/json"}
        if self.api_key:
            self.headers["Authorization"] = f"Bearer {self.api_key}"
        SAMPLES_DIR.mkdir(parents=True, exist_ok=True)

    def call(
        self,
        sample_name: str,
        method: str,
        path: str,
        body: dict | None = None,
        override_headers: dict | None = None,
    ) -> tuple[int, dict | list | int | str]:
        full_url = f"{self.base_url}{path}"
        hdrs = override_headers if override_headers is not None else self.headers
        t0 = time.time()
        resp = requests.request(method, full_url, headers=hdrs, json=body, timeout=30)
        elapsed_ms = int((time.time() - t0) * 1000)
        try:
            payload = resp.json()
        except Exception:
            payload = resp.text

        sample = {
            "request": {
                "method": method,
                "url": f"{{PREFECT_API_URL}}{path}",
                "headers": {"Authorization": f"Bearer {mask_key(self.api_key)}"} if "Authorization" in hdrs else {},
                **({"body": body} if body is not None else {}),
            },
            "response": {
                "status_code": resp.status_code,
                "elapsed_ms": elapsed_ms,
                "body": payload,
            },
        }
        (SAMPLES_DIR / f"{sample_name}.json").write_text(json.dumps(sample, indent=2))
        return resp.status_code, payload


def display_application_details() -> None:
    api = PrefectApiClient()
    mode = "Prefect Cloud" if "api.prefect.cloud" in api.base_url else "self-hosted server"
    print(f"Prefect API: {api.base_url} ({mode})")
    print(f"Auth header: Authorization: Bearer {mask_key(api.api_key)}\n")

    # 1. Flow
    st_flow, flow_obj = api.call("01_get_flow_by_name", "GET", f"/flows/name/{FLOW_NAME}")
    print(f"1. FLOW  (GET /flows/name/{FLOW_NAME}) -> HTTP {st_flow}")
    print("-" * 72)
    print(f"  id      : {flow_obj['id']}")
    print(f"  name    : {flow_obj['name']}")
    print(f"  created : {flow_obj['created'][:19].replace('T', ' ')} UTC")
    print(f"  tags    : {flow_obj.get('tags', [])}\n")

    # 2. Deployment
    st_dep, dep = api.call("02_get_deployment_by_name", "GET", f"/deployments/name/{FLOW_NAME}/{DEPLOYMENT_NAME}")
    schedules = [s.get("schedule", {}).get("cron") for s in dep.get("schedules", []) if s.get("schedule")]
    tzs = [s.get("schedule", {}).get("timezone") or "UTC" for s in dep.get("schedules", []) if s.get("schedule")]
    print(f"2. DEPLOYMENT  (GET /deployments/name/{FLOW_NAME}/{DEPLOYMENT_NAME}) -> HTTP {st_dep}")
    print("-" * 72)
    print(f"  id          : {dep['id']}")
    print(f"  name        : {dep['name']}")
    print(f"  status      : {dep.get('status')}")
    print(f"  paused      : {dep.get('paused')}")
    print(f"  schedule    : {schedules}")
    print(f"  timezone    : {tzs}")
    print(f"  version     : {dep.get('version')}")
    print(f"  tags        : {dep.get('tags', [])}")
    print(f"  work pool   : {dep.get('work_pool_name') or 'served process (flow.serve)'}")
    print(f"  last polled : {(dep.get('last_polled') or '')[:19].replace('T', ' ')} UTC")
    print(f"  created     : {dep['created'][:19].replace('T', ' ')} UTC\n")

    dep_id = dep["id"]

    # 3. Recent flow runs
    st_runs, runs = api.call(
        "03_filter_flow_runs",
        "POST",
        "/flow_runs/filter",
        {
            "deployments": {"id": {"any_": [dep_id]}},
            "flow_runs": {"state": {"type": {"not_any_": ["SCHEDULED", "PENDING"]}}},
            "sort": "START_TIME_DESC",
            "limit": 10,
        },
    )
    st_up, upcoming = api.call(
        "03b_upcoming_runs",
        "POST",
        "/flow_runs/filter",
        {
            "deployments": {"id": {"any_": [dep_id]}},
            "flow_runs": {"state": {"type": {"any_": ["SCHEDULED"]}}},
            "sort": "EXPECTED_START_TIME_ASC",
            "limit": 3,
        },
    )
    print(f"3. RECENT FLOW RUNS  (POST /flow_runs/filter) -> HTTP {st_runs}")
    print("-" * 72)
    print(f"  {'name':<24} {'state':<12} {'started':<24} {'duration(s)'}")
    for r in runs:
        started = (r.get("start_time") or "")[:19].replace("T", " ") + " UTC"
        dur = r.get("total_run_time") or 0.0
        print(f"  {r['name']:<24} {r['state_name']:<12} {started:<24} {dur:.1f}")
    next_times = [(u.get("expected_start_time") or "")[:19].replace("T", " ") + " UTC" for u in upcoming]
    print(f"  next scheduled: {next_times}\n")

    # 4. Run statistics
    def count_state(sample: str, state_type: str) -> tuple[int, int]:
        st, val = api.call(
            sample,
            "POST",
            "/flow_runs/count",
            {
                "deployments": {"id": {"any_": [dep_id]}},
                "flow_runs": {"state": {"type": {"any_": [state_type]}}},
            },
        )
        return st, int(val)

    st_cnt, n_comp = count_state("04_count_completed", "COMPLETED")
    _, n_fail = count_state("04_count_failed", "FAILED")
    _, n_run = count_state("04_count_running", "RUNNING")
    _, n_sched = count_state("04_count_scheduled", "SCHEDULED")
    denom = n_comp + n_fail
    rate = (n_comp / denom * 100.0) if denom > 0 else 0.0
    print(f"4. RUN STATISTICS  (POST /flow_runs/count) -> HTTP {st_cnt}")
    print("-" * 72)
    print(f"  completed={n_comp}  failed={n_fail}  scheduled={n_sched}  running={n_run}")
    print(f"  success rate: {rate:.1f}%\n")

    # 5. Task runs of latest flow run
    latest_run = runs[0]
    latest_id = latest_run["id"]
    latest_name = latest_run["name"]
    st_tasks, tasks = api.call(
        "05_filter_task_runs",
        "POST",
        "/task_runs/filter",
        {"flow_runs": {"id": {"any_": [latest_id]}}, "sort": "EXPECTED_START_TIME_ASC"},
    )
    print(f"5. TASK RUNS of '{latest_name}'  (POST /task_runs/filter) -> HTTP {st_tasks}")
    print("-" * 72)
    for t in tasks:
        dur = t.get("total_run_time") or 0.0
        print(f"  {t['name']:<34} {t['state_name']:<12} {dur:.2f}s")
    print()

    # 6. Logs of latest flow run
    st_logs, logs = api.call(
        "06_filter_logs",
        "POST",
        "/logs/filter",
        {
            "logs": {"flow_run_id": {"any_": [latest_id]}},
            "sort": "TIMESTAMP_ASC",
            "limit": 15,
        },
    )
    print(f"6. LOGS of '{latest_name}' (first 15)  (POST /logs/filter) -> HTTP {st_logs}")
    print("-" * 72)
    for entry in logs:
        ts = (entry.get("timestamp") or "")[:19].replace("T", " ") + " UTC"
        first_line = (entry.get("message") or "").splitlines()[0][:92]
        print(f"  {ts}  {first_line}")
    print()

    # 7. Latest artifacts
    st_art, arts = api.call(
        "07_filter_artifacts_latest",
        "POST",
        "/artifacts/latest/filter",
        {"sort": "KEY_ASC", "limit": 20},
    )
    print(f"7. ARTIFACTS  (POST /artifacts/latest/filter) -> HTTP {st_art}")
    print("-" * 72)
    for a in arts:
        if not (a.get("key") or "").startswith("churn-"):
            continue
        upd = (a.get("updated") or "")[:19].replace("T", " ") + " UTC"
        print(f"  {a['key']:<34} {a.get('type', ''):<10} {upd}")


def run_api_tests() -> None:
    api = PrefectApiClient()
    _, flow_obj = api.call("01_get_flow_by_name", "GET", f"/flows/name/{FLOW_NAME}")
    _, dep = api.call("02_get_deployment_by_name", "GET", f"/deployments/name/{FLOW_NAME}/{DEPLOYMENT_NAME}")
    _, runs = api.call(
        "03_filter_flow_runs",
        "POST",
        "/flow_runs/filter",
        {"deployments": {"id": {"any_": [dep["id"]]}}, "sort": "START_TIME_DESC", "limit": 1},
    )
    flow_id = flow_obj["id"]
    dep_id = dep["id"]
    run_id = runs[0]["id"]
    unknown_id = "00000000-0000-0000-0000-000000000000"

    tests = [
        ("t01_get_flow_by_id", "GET", f"/flows/{flow_id}", None, None, 200),
        ("t02_get_deployment_by_id", "GET", f"/deployments/{dep_id}", None, None, 200),
        ("t03_filter_deployments", "POST", "/deployments/filter", {"limit": 5}, None, 200),
        ("t04_flow_runs_count", "POST", "/flow_runs/count", {"deployments": {"id": {"any_": [dep_id]}}}, None, 200),
        ("t04b_get_flow_run_by_id", "GET", f"/flow_runs/{run_id}", None, None, 200),
        ("t05_flow_not_found", "GET", f"/flows/{unknown_id}", None, None, 404),
        ("t06_deployment_not_found", "GET", f"/deployments/{unknown_id}", None, None, 404),
        ("t07_invalid_sort_value", "POST", "/flow_runs/filter", {"sort": "INVALID_SORT"}, None, 422),
        ("t08_invalid_filter_body", "POST", "/flow_runs/filter", {"limit": "abc"}, None, 422),
    ]
    if "api.prefect.cloud" in api.base_url:
        tests.append(
            (
                "t09_invalid_api_key",
                "GET",
                f"/flows/{flow_id}",
                None,
                {"Authorization": "Bearer pnu_invalid_test_key_0000"},
                401,
            )
        )

    print("=" * 74)
    print("API TESTS (expected vs actual HTTP status)")
    print("=" * 74)
    all_ok = True
    for name, method, path, body, hdrs, expected in tests:
        actual, _ = api.call(name, method, path, body, override_headers=hdrs)
        tag = "PASS" if actual == expected else "FAIL"
        if actual != expected:
            all_ok = False
        print(f"  [{tag}] {method:<4} {path:<46} expected {expected}, got {actual}")
    print(f"\nSamples saved to api/samples/")
    if not all_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true", help="Run API status-code verification tests")
    args = parser.parse_args()
    if args.test:
        run_api_tests()
    else:
        display_application_details()

"""Data ingestion with remote download and local cache fallback."""
from __future__ import annotations

import pandas as pd
import requests

from src.config import DATA_URL, RAW_CACHE_PATH, ensure_dirs, relpath


def ingest(url: str = DATA_URL, timeout: int = 20) -> tuple[pd.DataFrame, str]:
    ensure_dirs()
    try:
        resp = requests.get(url, timeout=timeout)
        resp.raise_for_status()
        RAW_CACHE_PATH.write_bytes(resp.content)
        source = f"remote: {url}"
    except Exception:
        if not RAW_CACHE_PATH.exists():
            raise
        source = f"cache: {relpath(RAW_CACHE_PATH)}"
    df = pd.read_csv(RAW_CACHE_PATH)
    return df, source

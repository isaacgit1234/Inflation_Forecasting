"""Download series from FRED (Federal Reserve Bank of St. Louis).

Two routes, tried in this order:
1. Official JSON API  (needs a free key in the FRED_API_KEY environment variable)
2. Public CSV download (no key needed; used if no key is set)

Every successful download is cached to disk. If the network fails, the cache is
used and a warning is printed, so a daily job degrades gracefully instead of crashing.
"""
from __future__ import annotations

import io
import os
import time
import warnings
from pathlib import Path

import pandas as pd
import requests

API_URL = "https://api.stlouisfed.org/fred/series/observations"
CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"

# friendly name -> FRED series id
SERIES = {
    "cpi": "CPIAUCSL",        # CPI all items, SA, monthly (index level)
    "unemp": "UNRATE",        # unemployment rate, monthly
    "fedfunds": "FEDFUNDS",   # effective fed funds rate, monthly
    "bei": "T10YIE",          # 10-year breakeven inflation rate, DAILY (from 2003)
    "oil": "DCOILWTICO",      # WTI crude oil price, DAILY
}


class FredError(RuntimeError):
    pass


def _get(url: str, params: dict, retries: int = 3, timeout: int = 30, session=None) -> requests.Response:
    sess = session or requests
    last: Exception | None = None
    for attempt in range(retries):
        try:
            r = sess.get(url, params=params, timeout=timeout)
            if r.status_code == 200:
                return r
            last = FredError(f"HTTP {r.status_code} from {url}")
            if r.status_code in (400, 401, 403, 404):  # retrying will not help
                break
        except requests.RequestException as e:  # network problem: retry
            last = e
        time.sleep(1.5 * (attempt + 1))
    raise FredError(f"request failed: {last}")


def _parse_json(payload: dict) -> pd.Series:
    obs = payload.get("observations")
    if obs is None:
        raise FredError(f"unexpected API response: {str(payload)[:200]}")
    s = pd.Series(
        {pd.Timestamp(o["date"]): pd.to_numeric(o["value"], errors="coerce") for o in obs},
        dtype=float,
    )
    return s.dropna().sort_index()


def _parse_csv(text: str, series_id: str) -> pd.Series:
    df = pd.read_csv(io.StringIO(text))
    date_col, val_col = df.columns[0], df.columns[1]
    if val_col != series_id:
        raise FredError(f"unexpected CSV columns: {list(df.columns)}")
    s = pd.Series(
        pd.to_numeric(df[val_col], errors="coerce").to_numpy(),
        index=pd.to_datetime(df[date_col]),
        dtype=float,
    )
    return s.dropna().sort_index()


def fetch_series(series_id: str, api_key: str | None = None, start: str = "2002-01-01", session=None) -> pd.Series:
    """Download one series. Returns a float Series with a DatetimeIndex (missing values dropped)."""
    if api_key:
        params = {
            "series_id": series_id,
            "api_key": api_key,
            "file_type": "json",
            "observation_start": start,
        }
        return _parse_json(_get(API_URL, params, session=session).json())
    r = _get(CSV_URL, {"id": series_id, "cosd": start}, session=session)
    return _parse_csv(r.text, series_id)


def _cache_path(cache_dir: Path, series_id: str) -> Path:
    return Path(cache_dir) / f"{series_id}.csv"


def get_series(
    name: str,
    api_key: str | None = None,
    cache_dir: str | Path = "data/cache",
    start: str = "2002-01-01",
    session=None,
) -> pd.Series:
    """Fetch a named series, refresh the cache, and fall back to the cache on failure."""
    sid = SERIES[name]
    path = _cache_path(Path(cache_dir), sid)
    try:
        s = fetch_series(sid, api_key=api_key, start=start, session=session)
        if s.empty:
            raise FredError(f"{sid}: empty download")
        path.parent.mkdir(parents=True, exist_ok=True)
        s.rename(sid).to_csv(path, index_label="date")
        return s
    except (FredError, requests.RequestException) as e:
        if path.exists():
            warnings.warn(f"{sid}: download failed ({e}); using cached copy {path}", stacklevel=2)
            df = pd.read_csv(path, parse_dates=["date"], index_col="date")
            return df.iloc[:, 0].astype(float)
        raise FredError(f"{sid}: download failed and no cache available: {e}") from e


def load_all(api_key: str | None = None, cache_dir: str | Path = "data/cache", start: str = "2002-01-01", session=None) -> dict[str, pd.Series]:
    key = api_key if api_key is not None else os.environ.get("FRED_API_KEY") or None
    return {n: get_series(n, key, cache_dir, start, session) for n in SERIES}

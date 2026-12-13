"""Daily job: download latest data, nowcast the next unpublished CPI month, append to history.

Usage:
  python scripts/daily_nowcast.py                 # real FRED data, as of today
  python scripts/daily_nowcast.py --as-of 2024-03-20
  python scripts/daily_nowcast.py --demo          # SYNTHETIC data, just to test the plumbing

Set FRED_API_KEY to use the official API; without it the public CSV endpoint is used.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from inflcast.live import append_history, load_data, with_ml_average  # noqa: E402
from inflcast.models import build_models  # noqa: E402
from inflcast.nowcast import build_features, live_nowcast  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--as-of", default=None, help="YYYY-MM-DD (default: today)")
    ap.add_argument("--demo", action="store_true", help="use synthetic data (NOT real)")
    ap.add_argument("--history", default=str(ROOT / "results" / "nowcast_history.csv"))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    data = load_data(demo=args.demo, cache_dir=ROOT / "data" / "cache")
    as_of = pd.Timestamp(args.as_of) if args.as_of else pd.Timestamp.today().normalize()

    # In demo mode keep the history file separate so synthetic rows never mix with real ones.
    history = Path(args.history)
    if args.demo:
        history = history.with_name("nowcast_history_DEMO.csv")
        as_of = min(as_of, data["bei"].index[-1])

    X, _ = build_features(data["cpi"], data["unemp"], data["fedfunds"], data["bei"], data["oil"], as_of=as_of)
    models = build_models(list(X.columns), seed=args.seed)
    nc = live_nowcast(data, models, as_of)
    hist = append_history(history, nc)

    print(f"{'DEMO (synthetic) ' if args.demo else ''}Nowcast as of {nc.as_of.date()}")
    print(f"  last published CPI month : {nc.last_published}")
    print(f"  nowcasting month         : {nc.target_month}  (annualised m/m %)")
    print(f"  training rows            : {nc.n_train}")
    for k, v in with_ml_average(nc.predictions).items():
        print(f"  {k:<17}: {v:6.2f}")
    print(f"History file: {history}  ({len(hist)} rows)")


if __name__ == "__main__":
    main()

"""Expanding-window backtest of the monthly nowcast (same evaluation logic as the quarterly study).

Usage:
  python scripts/backtest_nowcast.py                    # real FRED data
  python scripts/backtest_nowcast.py --first-test 2012-01 --refit-every 3
  python scripts/backtest_nowcast.py --demo             # SYNTHETIC data, plumbing test only
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from inflcast.evaluate import expanding_window_forecast, summarise  # noqa: E402
from inflcast.live import load_data, with_ml_average  # noqa: E402
from inflcast.models import BENCHMARK, build_models  # noqa: E402
from inflcast.nowcast import build_features, training_table  # noqa: E402
from inflcast.plots import plot_cum_sq_error_diff, plot_forecasts, plot_rmse  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--first-test", default="2012-01")
    ap.add_argument("--refit-every", type=int, default=3, help="re-estimate every k months (speed)")
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    tag = "_DEMO" if args.demo else ""
    out = ROOT / "results"
    figs = out / "figures"
    figs.mkdir(parents=True, exist_ok=True)

    data = load_data(demo=args.demo, cache_dir=ROOT / "data" / "cache")
    X, y = build_features(data["cpi"], data["unemp"], data["fedfunds"], data["bei"], data["oil"])
    X, y = training_table(X, y)
    print(f"{'DEMO (synthetic) ' if args.demo else ''}rows: {len(X)}  {X.index[0]}..{X.index[-1]}  features: {X.shape[1]}")

    models = build_models(list(X.columns), seed=args.seed)
    first = pd.Period(args.first_test, freq="M")
    preds = expanding_window_forecast(X, y, models, first_test=first, horizon=1, refit_every=args.refit_every)
    preds = with_ml_average(preds)

    cols = [c for c in preds.columns if c != "actual"]
    preds = preds[cols + ["actual"]]
    preds.to_csv(out / f"nowcast_backtest_predictions{tag}.csv")

    pd.set_option("display.float_format", lambda v: f"{v:0.3f}")
    covid = pd.Period("2020-03", freq="M")
    for label, sl in [
        ("Full test sample", preds),
        ("Pre-COVID (to 2020-02)", preds.loc[: covid - 1]),
        ("2020-03 onward", preds.loc[covid:]),
    ]:
        if len(sl) < 12:
            continue
        s = summarise(sl, BENCHMARK, horizon=1)
        s.to_csv(out / f"nowcast_metrics_{label.split()[0].lower()}{tag}.csv", index=False)
        print(f"\n=== {label} (n={len(sl)}) ===")
        print(s.to_string(index=False))

    summarise(preds, BENCHMARK, horizon=1).to_csv(out / f"nowcast_metrics{tag}.csv", index=False)

    show = [BENCHMARK, "Ridge", "RandomForest", "MLAvg"]
    plot_forecasts(preds, show, figs / f"nowcast_forecasts{tag}.png")
    plot_rmse(summarise(preds, BENCHMARK, horizon=1), BENCHMARK, figs / f"nowcast_rmse{tag}.png")
    plot_cum_sq_error_diff(preds, [m for m in show if m != BENCHMARK], BENCHMARK, figs / f"nowcast_cum_sse{tag}.png")


if __name__ == "__main__":
    main()

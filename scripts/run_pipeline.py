"""End-to-end pipeline: data -> features -> expanding-window forecasts -> metrics -> figures.

Usage:  python scripts/run_pipeline.py [--horizon 1] [--test-start 1985Q1]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.inspection import permutation_importance

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from inflcast.data import load_macro  # noqa: E402
from inflcast.evaluate import expanding_window_forecast, summarise  # noqa: E402
from inflcast.features import make_supervised  # noqa: E402
from inflcast.models import BENCHMARK, build_models  # noqa: E402
from inflcast.plots import (  # noqa: E402
    plot_cum_sq_error_diff,
    plot_forecasts,
    plot_importance,
    plot_rmse,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizon", type=int, default=1, help="forecast horizon in quarters")
    ap.add_argument("--test-start", default="1985Q1", help="first forecast origin, e.g. 1985Q1")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    np.random.seed(args.seed)
    results = ROOT / "results"
    figs = results / "figures"
    figs.mkdir(parents=True, exist_ok=True)

    df = load_macro()
    X, y = make_supervised(df, horizon=args.horizon)
    print(f"Data: {df.index[0]}..{df.index[-1]}  supervised rows: {len(X)}  features: {X.shape[1]}")

    models = build_models(list(X.columns), seed=args.seed)
    first_test = pd.Period(args.test_start, freq="Q")
    preds = expanding_window_forecast(X, y, models, first_test=first_test, horizon=args.horizon)
    print(f"Forecast origins: {preds.index[0]}..{preds.index[-1]}  (n={len(preds)})")

    summary = summarise(preds, BENCHMARK, horizon=args.horizon)
    pre_crisis = preds.loc[: pd.Period("2007Q4", freq="Q")]
    summary_pre = summarise(pre_crisis, BENCHMARK, horizon=args.horizon)

    preds.to_csv(results / "predictions.csv")
    summary.to_csv(results / "metrics_full.csv", index=False)
    summary_pre.to_csv(results / "metrics_pre2008.csv", index=False)

    pd.set_option("display.float_format", lambda v: f"{v:0.3f}")
    print("\n=== Full out-of-sample period ===")
    print(summary.to_string(index=False))
    print("\n=== Excluding the 2008 crisis (origins up to 2007Q4) ===")
    print(summary_pre.to_string(index=False))

    # Figures
    show = ["AR", "Lasso", "RandomForest", "GradientBoosting"]
    plot_forecasts(preds, show, figs / "forecasts.png")
    plot_rmse(summary, BENCHMARK, figs / "rmse.png")
    plot_cum_sq_error_diff(preds, [m for m in show if m != BENCHMARK], BENCHMARK, figs / "cum_sse_advantage.png")

    # Interpretation: fit on all data, permutation importance on the last 60 quarters.
    # (Descriptive only. It says what the fitted model uses, not what is causal.)
    rf = clone(models["RandomForest"]).fit(X, y)
    tail = slice(-60, None)
    pi = permutation_importance(
        rf, X.iloc[tail], y.iloc[tail], n_repeats=20, random_state=args.seed,
        scoring="neg_root_mean_squared_error",
    )
    imp = pd.Series(pi.importances_mean, index=X.columns).sort_values(ascending=False)
    imp.to_csv(results / "rf_permutation_importance.csv", header=["rmse_increase"])
    plot_importance(imp, figs / "rf_importance.png", "Random forest: permutation importance (RMSE increase)")
    print("\nTop random-forest features:\n", imp.head(6).to_string())

    lasso = clone(models["Lasso"]).fit(X, y)
    coef = pd.Series(lasso[-1].coef_, index=X.columns)
    coef.to_csv(results / "lasso_coefficients.csv", header=["standardised_coef"])
    print("\nLasso non-zero coefficients (standardised):\n", coef[coef != 0].round(3).to_string())


if __name__ == "__main__":
    main()

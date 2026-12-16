"""Ablation: do the daily inputs or the ML models explain the nowcast gain over AR?

Runs the repo's own expanding-window backtest (same data cache, same model zoo,
same settings as scripts/backtest_nowcast.py) on four feature sets, then compares.
Nothing else in the repo is modified.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from inflcast.evaluate import expanding_window_forecast, rmse  # noqa: E402
from inflcast.live import ML_MODELS, load_data, with_ml_average  # noqa: E402
from inflcast.models import build_models  # noqa: E402
from inflcast.nowcast import build_features, training_table  # noqa: E402
from inflcast.stats import dm_test  # noqa: E402

data = load_data(demo=False, cache_dir=ROOT / "data" / "cache")
X, y = build_features(data["cpi"], data["unemp"], data["fedfunds"], data["bei"], data["oil"])
X, y = training_table(X, y)
print("rows", len(X), X.index[0], X.index[-1], list(X.columns))

INFL = ["infl_l0", "infl_l1", "infl_l2"]
MONTHLY = ["unemp_l0", "d_unemp_l0", "fedfunds_l0"]
DAILY = ["bei", "bei_chg", "oil_pct"]
SETS = {
    "A infl lags only": INFL,
    "B + monthly macro (no daily)": INFL + MONTHLY,
    "C + daily only (no monthly macro)": INFL + DAILY,
    "D all (as in README)": INFL + MONTHLY + DAILY,
}

first = pd.Period("2012-01", freq="M")
all_preds = {}
for name, cols in SETS.items():
    Xs = X[cols]
    models = build_models(list(Xs.columns), seed=0)
    models["OLS"] = LinearRegression()
    p = expanding_window_forecast(Xs, y, models, first_test=first, horizon=1, refit_every=3)
    p = with_ml_average(p)
    all_preds[name] = p
    print("done", name, flush=True)

# sanity check: set D must reproduce the repo's stored backtest
stored = pd.read_csv(ROOT / "results" / "nowcast_backtest_predictions.csv", index_col=0)
d = all_preds["D all (as in README)"]
for m in ["AR", "Ridge", "Lasso", "RandomForest", "GradientBoosting", "MLAvg"]:
    diff = np.max(np.abs(d[m].to_numpy() - stored[m].to_numpy()))
    print(f"reproduction check {m}: max abs diff vs stored = {diff:.2e}")

actual = d["actual"]
ar_err = actual - d["AR"]
print(f"\nn forecasts = {len(actual)}; AR RMSE = {rmse(ar_err):.3f}")

rows = []
for name, p in all_preds.items():
    for m in ["Ridge", "Lasso", "RandomForest", "GradientBoosting", "MLAvg", "OLS"]:
        e = actual - p[m]
        dm, pv = dm_test(e, ar_err, h=1)
        rows.append({"features": name, "model": m, "RMSE": rmse(e),
                     "RMSE_vs_AR": rmse(e) / rmse(ar_err), "DM_p_vs_AR": pv})
res = pd.DataFrame(rows)
res.to_csv(str(ROOT / "results" / "ablation_results.csv"), index=False)
pd.set_option("display.width", 200)
pd.set_option("display.float_format", lambda v: f"{v:0.3f}")
print("\nRMSE relative to AR (below 1 = better than AR)")
print(res.pivot(index="model", columns="features", values="RMSE_vs_AR").to_string())
print("\nDM p-value vs AR")
print(res.pivot(index="model", columns="features", values="DM_p_vs_AR").to_string())

# does adding the daily inputs help the SAME model? (D vs B, C vs A)
print("\nSame model, with vs without the daily inputs (DM test, loss = squared error)")
for m in ["Ridge", "Lasso", "RandomForest", "GradientBoosting", "MLAvg", "OLS"]:
    for with_, without in [("D all (as in README)", "B + monthly macro (no daily)"),
                           ("C + daily only (no monthly macro)", "A infl lags only")]:
        ew = actual - all_preds[with_][m]
        eo = actual - all_preds[without][m]
        dm, pv = dm_test(ew, eo, h=1)
        print(f"{m:17s} {with_[:1]} vs {without[:1]}: RMSE {rmse(ew):.3f} vs {rmse(eo):.3f} "
              f"({100*(rmse(ew)/rmse(eo)-1):+.1f}%), DM p = {pv:.4f}")

# does the ML model beat plain OLS when both see the same inputs? (set D)
print("\nML vs plain OLS, same inputs (set D)")
e_ols = actual - d["OLS"]
for m in ["Ridge", "Lasso", "RandomForest", "GradientBoosting", "MLAvg"]:
    e = actual - d[m]
    dm, pv = dm_test(e, e_ols, h=1)
    print(f"{m:17s} RMSE {rmse(e):.3f} vs OLS {rmse(e_ols):.3f} ({100*(rmse(e)/rmse(e_ols)-1):+.1f}%), DM p = {pv:.4f}")
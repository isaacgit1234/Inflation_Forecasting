"""Pseudo out-of-sample evaluation with an expanding window."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone

from .stats import dm_test


def expanding_window_forecast(
    X: pd.DataFrame,
    y: pd.Series,
    models: dict[str, BaseEstimator],
    first_test: pd.Period,
    horizon: int = 1,
    refit_every: int = 1,
) -> pd.DataFrame:
    """Re-estimate each model on all data available at each forecast origin.

    At origin t (a row of X), the training set is every row s whose target
    y[s] = infl[s + horizon] is already observed, i.e. s + horizon <= t.
    The model then predicts the row-t target (inflation at t + horizon).

    Returns a DataFrame indexed by origin period with one column per model
    plus an 'actual' column.
    """
    if not X.index.equals(y.index):
        raise ValueError("X and y must share the same index")

    idx = X.index
    start = idx.get_loc(first_test)
    out = {name: [] for name in models}
    origins = []
    fitted: dict[str, BaseEstimator] = {}

    for step, i in enumerate(range(start, len(idx))):
        origin = idx[i]
        # rows s with period(s) + horizon <= origin. Rows are consecutive quarters,
        # so that is every row with position <= i - horizon.
        train_end = i - horizon + 1  # exclusive
        if train_end < 10:
            raise ValueError("training window too small; choose a later first_test")
        X_tr, y_tr = X.iloc[:train_end], y.iloc[:train_end]

        for name, proto in models.items():
            if step % refit_every == 0 or name not in fitted:
                fitted[name] = clone(proto).fit(X_tr, y_tr)
            out[name].append(float(fitted[name].predict(X.iloc[[i]])[0]))
        origins.append(origin)

    preds = pd.DataFrame(out, index=pd.PeriodIndex(origins))
    preds["actual"] = y.loc[preds.index].to_numpy()
    return preds


def rmse(e) -> float:
    return float(np.sqrt(np.mean(np.square(e))))


def mae(e) -> float:
    return float(np.mean(np.abs(e)))


def summarise(preds: pd.DataFrame, benchmark: str, horizon: int = 1) -> pd.DataFrame:
    """RMSE, MAE, relative RMSE vs the benchmark and a Diebold-Mariano test."""
    models = [c for c in preds.columns if c != "actual"]
    errors = {m: preds["actual"] - preds[m] for m in models}
    bench_rmse = rmse(errors[benchmark])

    rows = []
    for m in models:
        e = errors[m]
        if m == benchmark:
            dm, p = np.nan, np.nan
        else:
            dm, p = dm_test(e, errors[benchmark], h=horizon)
        rows.append(
            {
                "model": m,
                "RMSE": rmse(e),
                "MAE": mae(e),
                f"RMSE_rel_{benchmark}": rmse(e) / bench_rmse,
                "DM_stat": dm,
                "DM_pvalue": p,
                "n_forecasts": len(e),
            }
        )
    return pd.DataFrame(rows).sort_values("RMSE").reset_index(drop=True)

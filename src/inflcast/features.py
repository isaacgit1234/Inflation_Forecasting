"""Turn the macro panel into a supervised-learning table without look-ahead.

Row t of X contains only information available at the END of quarter t.
Row t of y is inflation in quarter t + horizon.
"""
from __future__ import annotations

import pandas as pd

# variable -> number of lags (lag 0 = the value observed at time t)
DEFAULT_LAGS: dict[str, int] = {
    "infl": 4,
    "gdp_growth": 2,
    "dpi_growth": 1,
    "m1_growth": 2,
    "unemp": 1,
    "d_unemp": 1,
    "tbill": 1,
    "d_tbill": 1,
}


def feature_name(var: str, lag: int) -> str:
    return f"{var}_l{lag}"


def make_supervised(
    df: pd.DataFrame,
    lags: dict[str, int] | None = None,
    horizon: int = 1,
    target: str = "infl",
) -> tuple[pd.DataFrame, pd.Series]:
    """Build (X, y) where y[t] = df[target][t + horizon] and X[t] uses data <= t."""
    if horizon < 1:
        raise ValueError("horizon must be >= 1")
    lags = DEFAULT_LAGS if lags is None else lags

    cols = {}
    for var, n_lags in lags.items():
        for k in range(n_lags):
            cols[feature_name(var, k)] = df[var].shift(k)  # shift(k) = value at t-k
    X = pd.DataFrame(cols, index=df.index)
    y = df[target].shift(-horizon).rename("target")  # value at t+h, aligned to row t

    keep = X.notna().all(axis=1) & y.notna()
    return X.loc[keep], y.loc[keep]

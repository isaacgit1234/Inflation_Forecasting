"""SYNTHETIC data with the same shape as the FRED series.

For tests and offline demos ONLY. The numbers are simulated and mean nothing
about the real economy. Never report results produced from this module.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def make_synthetic(start: str = "2003-01-02", end: str = "2025-06-30", seed: int = 0) -> dict[str, pd.Series]:
    rng = np.random.default_rng(seed)
    days = pd.bdate_range(start, end)
    n = len(days)

    # daily breakeven: slow mean-reverting AR(1) around 2.2
    bei = np.empty(n)
    bei[0] = 2.2
    for t in range(1, n):
        bei[t] = 2.2 + 0.995 * (bei[t - 1] - 2.2) + rng.normal(scale=0.03)
    bei = pd.Series(bei, index=days)

    # daily oil: log random walk
    oil = pd.Series(60 * np.exp(np.cumsum(rng.normal(scale=0.02, size=n))), index=days)

    months = pd.period_range(days[0].to_period("M"), days[-1].to_period("M"), freq="M")
    bei_m = bei.groupby(bei.index.to_period("M")).mean().reindex(months)
    oil_m = oil.groupby(oil.index.to_period("M")).mean().reindex(months)
    oil_pct = 100 * (oil_m / oil_m.shift(1) - 1)

    # monthly annualised inflation: persistence + breakeven + oil pass-through + noise
    infl = np.zeros(len(months))
    for t in range(1, len(months)):
        op = 0.0 if np.isnan(oil_pct.iloc[t]) else oil_pct.iloc[t]
        infl[t] = 0.9 + 0.35 * infl[t - 1] + 0.6 * (bei_m.iloc[t] - 2.2) + 0.08 * op + rng.normal(scale=1.2)
    cpi_level = 200.0 * np.exp(np.cumsum(infl) / 1200.0)
    cpi = pd.Series(cpi_level, index=months.to_timestamp())

    unemp = pd.Series(5.5 + np.cumsum(rng.normal(scale=0.1, size=len(months))), index=months.to_timestamp()).clip(3, 11)
    fedfunds = pd.Series((2.0 + np.cumsum(rng.normal(scale=0.05, size=len(months)))), index=months.to_timestamp()).clip(0.05, 6)
    return {"cpi": cpi, "unemp": unemp, "fedfunds": fedfunds, "bei": bei, "oil": oil}

"""Forecast-comparison statistics."""
from __future__ import annotations

import numpy as np
from scipy import stats


def dm_test(e_model, e_benchmark, h: int = 1, power: int = 2) -> tuple[float, float]:
    """Diebold-Mariano test with the Harvey-Leybourne-Newbold small-sample correction.

    Loss differential d_t = |e_model|^power - |e_benchmark|^power.
    Negative statistic  -> model has the LOWER loss (beats the benchmark).
    Returns (statistic, two-sided p-value from a t(T-1) distribution).
    """
    e1 = np.asarray(e_model, dtype=float)
    e2 = np.asarray(e_benchmark, dtype=float)
    if e1.shape != e2.shape:
        raise ValueError("error series must have the same length")
    d = np.abs(e1) ** power - np.abs(e2) ** power
    T = d.size
    dbar = d.mean()

    # long-run variance of d_bar using autocovariances up to lag h-1
    dc = d - dbar
    gamma0 = np.dot(dc, dc) / T
    lrv = gamma0
    for k in range(1, h):
        gk = np.dot(dc[k:], dc[:-k]) / T
        lrv += 2.0 * gk
    if lrv <= 0:
        return 0.0, 1.0

    dm = dbar / np.sqrt(lrv / T)
    hln = np.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    dm *= hln
    p = 2.0 * (1.0 - stats.t.cdf(abs(dm), df=T - 1))
    return float(dm), float(p)

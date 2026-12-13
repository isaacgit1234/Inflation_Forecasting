"""Mixed-frequency inflation nowcast.

Target
------
u = the first month whose CPI has NOT been published yet as of a given date D.
y_u = annualised month-on-month CPI inflation, 1200 * dlog(CPI_u).

Information set at D (no look-ahead)
------------------------------------
* CPI: month k is assumed published on day CPI_RELEASE_DAY of month k+1.
* Monthly macro (unemployment, fed funds): values for month u-1.
* Daily market data (10-year breakeven inflation, WTI oil): average of the days
  of month u observed up to D ("month-to-date"). This is what makes the nowcast
  move every day.

Training uses full-month averages of the daily series, while live nowcasting uses
a partial month. That is the standard bridge-equation approximation: early in a
month the daily averages are noisier than the training features.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

CPI_RELEASE_DAY = 15      # approximation; the true BLS date varies between ~10th and ~15th
N_INFL_LAGS = 3
OIL_PCT_CLIP = 50.0       # guards against crazy ratios in extreme months (e.g. April 2020)


def annualised_mom(cpi: pd.Series) -> pd.Series:
    """Month-on-month log growth of the CPI level, annualised (x1200, in % per year)."""
    return 1200.0 * np.log(cpi).diff()


def to_month_index(s: pd.Series) -> pd.Series:
    """Re-index a date-stamped series by monthly Period (monthly series are dated the 1st)."""
    out = s.copy()
    out.index = pd.DatetimeIndex(out.index).to_period("M")
    return out[~out.index.duplicated(keep="last")]


def last_published_month(cpi: pd.Series, as_of: pd.Timestamp, release_day: int = CPI_RELEASE_DAY) -> pd.Period | None:
    """Latest CPI month whose (assumed) release date is on or before `as_of`."""
    months = to_month_index(cpi).index
    released = [m for m in months if (m + 1).to_timestamp() + pd.Timedelta(days=release_day - 1) <= as_of]
    return max(released) if released else None


def daily_to_monthly(daily: pd.Series, as_of: pd.Timestamp | None = None) -> pd.Series:
    """Average of the daily observations in each month, using only days <= as_of."""
    d = daily.dropna()
    if as_of is not None:
        d = d[d.index <= as_of]
    m = d.groupby(d.index.to_period("M")).mean()
    return m


def build_features(
    cpi: pd.Series,
    unemp: pd.Series,
    fedfunds: pd.Series,
    bei: pd.Series,
    oil: pd.Series,
    as_of: pd.Timestamp | None = None,
    n_lags: int = N_INFL_LAGS,
    horizon_months: int = 1,
) -> tuple[pd.DataFrame, pd.Series]:
    """Return (X, y) indexed by TARGET month u.

    If `as_of` is given, every input is truncated to what was known on that date and
    X gets one extra final row: the month to nowcast (its y is NaN).
    """
    cpi_m = to_month_index(cpi)
    if as_of is not None:
        k = last_published_month(cpi, as_of)
        if k is None:
            raise ValueError("no CPI month published yet as of this date")
        cpi_m = cpi_m.loc[:k]
    infl = annualised_mom(cpi_m).dropna()

    nxt = cpi_m.index[-1] + 1  # first unpublished month
    months = pd.period_range(infl.index[0], nxt, freq="M")
    infl = infl.reindex(months)  # last row (nxt) is NaN = unknown target

    macro_cut = lambda s: to_month_index(s) if as_of is None else to_month_index(s[s.index <= as_of])
    unemp_m = macro_cut(unemp).reindex(months).ffill(limit=2)
    ff_m = macro_cut(fedfunds).reindex(months).ffill(limit=2)

    bei_m = daily_to_monthly(bei, as_of).reindex(months)
    oil_m = daily_to_monthly(oil, as_of).reindex(months)

    X = pd.DataFrame(index=months)
    for k in range(n_lags):
        X[f"infl_l{k}"] = infl.shift(1 + k)            # l0 = most recent PUBLISHED month
    X["unemp_l0"] = unemp_m.shift(1)
    X["d_unemp_l0"] = unemp_m.shift(1) - unemp_m.shift(2)
    X["fedfunds_l0"] = ff_m.shift(1)
    X["bei"] = bei_m                                   # current-month (month-to-date) average
    X["bei_chg"] = bei_m - bei_m.shift(1)
    X["oil_pct"] = (100.0 * (oil_m / oil_m.shift(1) - 1.0)).clip(-OIL_PCT_CLIP, OIL_PCT_CLIP)

    y = infl.rename("target")
    return X, y


def training_table(X: pd.DataFrame, y: pd.Series) -> tuple[pd.DataFrame, pd.Series]:
    """Rows with complete features and a known target."""
    keep = X.notna().all(axis=1) & y.notna()
    return X.loc[keep], y.loc[keep]


@dataclass
class Nowcast:
    as_of: pd.Timestamp
    target_month: pd.Period
    last_published: pd.Period
    predictions: dict[str, float]
    features: dict[str, float]
    n_train: int


def live_nowcast(
    data: dict[str, pd.Series],
    models: dict,
    as_of: pd.Timestamp,
    min_train: int = 60,
) -> Nowcast:
    """Fit every model on data known at `as_of` and predict the first unpublished month."""
    from sklearn.base import clone

    X, y = build_features(
        data["cpi"], data["unemp"], data["fedfunds"], data["bei"], data["oil"], as_of=as_of
    )
    X_tr, y_tr = training_table(X, y)
    if len(X_tr) < min_train:
        raise ValueError(f"only {len(X_tr)} training rows (< {min_train})")

    live_row = X.iloc[[-1]]
    if live_row.isna().any(axis=1).iloc[0]:
        missing = live_row.columns[live_row.isna().iloc[0]].tolist()
        raise ValueError(f"live feature row has missing values: {missing}")

    preds = {n: float(clone(m).fit(X_tr, y_tr).predict(live_row)[0]) for n, m in models.items()}
    return Nowcast(
        as_of=pd.Timestamp(as_of),
        target_month=live_row.index[0],
        last_published=live_row.index[0] - 1,
        predictions=preds,
        features={c: float(live_row[c].iloc[0]) for c in live_row.columns},
        n_train=len(X_tr),
    )

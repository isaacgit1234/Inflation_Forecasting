"""Load and clean the US quarterly macro dataset bundled with statsmodels.

The dataset is shipped inside the statsmodels package, so the project runs
fully offline and is reproducible (US quarterly data, 1959Q1 - 2009Q3).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm


def annualised_growth(s: pd.Series) -> pd.Series:
    """Quarter-on-quarter log growth, annualised (x400, i.e. in % per year)."""
    return 400.0 * np.log(s).diff()


def load_macro() -> pd.DataFrame:
    """Return a clean quarterly DataFrame indexed by a quarterly PeriodIndex.

    Columns
    -------
    infl       annualised CPI inflation (%), computed from the CPI level
    gdp_growth annualised real GDP growth (%)
    dpi_growth annualised real disposable income growth (%)
    m1_growth  annualised M1 money growth (%)
    unemp      unemployment rate (%)
    d_unemp    quarterly change in the unemployment rate (pp)
    tbill      3-month T-bill rate (%)
    d_tbill    quarterly change in the T-bill rate (pp)

    The 'infl' and 'realint' columns that ship with the raw data are ignored:
    the raw 'infl' starts with an artificial 0, so inflation is rebuilt from CPI.
    """
    raw = sm.datasets.macrodata.load_pandas().data.copy()
    idx = pd.PeriodIndex.from_fields(
        year=raw["year"].astype(int), quarter=raw["quarter"].astype(int), freq="Q"
    )
    raw.index = idx

    df = pd.DataFrame(index=idx)
    df["infl"] = annualised_growth(raw["cpi"])
    df["gdp_growth"] = annualised_growth(raw["realgdp"])
    df["dpi_growth"] = annualised_growth(raw["realdpi"])
    df["m1_growth"] = annualised_growth(raw["m1"])
    df["unemp"] = raw["unemp"]
    df["d_unemp"] = raw["unemp"].diff()
    df["tbill"] = raw["tbilrate"]
    df["d_tbill"] = raw["tbilrate"].diff()

    # The first row is NaN because of differencing.
    df = df.dropna()
    return df

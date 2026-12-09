import numpy as np
import pandas as pd

from inflcast.features import make_supervised


def _toy(n=40, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.period_range("2000Q1", periods=n, freq="Q")
    return pd.DataFrame({"infl": rng.normal(size=n), "x": rng.normal(size=n)}, index=idx)


def test_target_is_future_value():
    df = _toy()
    X, y = make_supervised(df, lags={"infl": 2, "x": 1}, horizon=2)
    t = X.index[5]
    assert y.loc[t] == df["infl"].loc[t + 2]


def test_features_use_only_past_and_present():
    df = _toy()
    lags = {"infl": 3, "x": 2}
    X, _ = make_supervised(df, lags=lags, horizon=1)
    t = X.index[10]

    # Corrupt everything strictly after t: X.loc[t] must not change.
    df2 = df.copy()
    df2.loc[df2.index > t, ["infl", "x"]] = 999.0
    X2, _ = make_supervised(df2, lags=lags, horizon=1)
    pd.testing.assert_series_equal(X.loc[t], X2.loc[t])


def test_lag_columns_are_correct():
    df = _toy()
    X, _ = make_supervised(df, lags={"infl": 3}, horizon=1)
    t = X.index[4]
    assert X.loc[t, "infl_l0"] == df["infl"].loc[t]
    assert X.loc[t, "infl_l2"] == df["infl"].loc[t - 2]


def test_no_missing_values_and_aligned_index():
    df = _toy()
    X, y = make_supervised(df, lags={"infl": 4}, horizon=1)
    assert not X.isna().any().any()
    assert not y.isna().any()
    assert X.index.equals(y.index)

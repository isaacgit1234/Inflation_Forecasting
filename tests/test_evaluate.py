import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, RegressorMixin

from inflcast.evaluate import expanding_window_forecast, summarise
from inflcast.features import make_supervised


class Spy(BaseEstimator, RegressorMixin):
    """Records the last training row's period so we can check for leakage."""

    log: list = []

    def fit(self, X, y=None):
        Spy.log.append(X.index[-1])
        return self

    def predict(self, X):
        return np.zeros(len(X))


def _toy(n=60):
    idx = pd.period_range("1990Q1", periods=n, freq="Q")
    rng = np.random.default_rng(0)
    return pd.DataFrame({"infl": rng.normal(size=n)}, index=idx)


@pytest.mark.parametrize("horizon", [1, 2, 4])
def test_training_data_never_contains_unobserved_targets(horizon):
    X, y = make_supervised(_toy(), lags={"infl": 2}, horizon=horizon)
    Spy.log = []
    first = X.index[30]
    preds = expanding_window_forecast(X, y, {"spy": Spy()}, first_test=first, horizon=horizon)
    assert len(Spy.log) == len(preds)
    for origin, last_train_row in zip(preds.index, Spy.log):
        # target of last training row is at last_train_row + horizon; must be known at origin
        assert last_train_row + horizon <= origin


def test_expanding_window_grows():
    X, y = make_supervised(_toy(), lags={"infl": 2}, horizon=1)
    Spy.log = []
    expanding_window_forecast(X, y, {"spy": Spy()}, first_test=X.index[30], horizon=1)
    assert Spy.log == sorted(Spy.log) and len(set(Spy.log)) == len(Spy.log)


def test_summarise_benchmark_relative_rmse_is_one():
    idx = pd.period_range("2000Q1", periods=30, freq="Q")
    rng = np.random.default_rng(3)
    actual = rng.normal(size=30)
    preds = pd.DataFrame(
        {"AR": actual + rng.normal(scale=0.5, size=30), "M": actual + rng.normal(scale=0.2, size=30), "actual": actual},
        index=idx,
    )
    s = summarise(preds, "AR").set_index("model")
    assert s.loc["AR", "RMSE_rel_AR"] == pytest.approx(1.0)
    assert s.loc["M", "RMSE_rel_AR"] < 1.0

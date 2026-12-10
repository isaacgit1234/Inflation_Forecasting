"""Benchmarks (naive, AR) and machine-learning forecasters.

Every model follows the scikit-learn fit/predict API and takes a DataFrame
whose columns are named like 'infl_l0', 'gdp_growth_l1', ...
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LassoCV, LinearRegression, RidgeCV
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler


class RandomWalk(BaseEstimator, RegressorMixin):
    """Forecast = latest observed inflation."""

    def fit(self, X, y=None):
        return self

    def predict(self, X):
        return X["infl_l0"].to_numpy()


class RollingMean(BaseEstimator, RegressorMixin):
    """Forecast = average of the last k quarters of inflation (Atkeson-Ohanian style)."""

    def __init__(self, k: int = 4):
        self.k = k

    def fit(self, X, y=None):
        return self

    def predict(self, X):
        cols = [f"infl_l{i}" for i in range(self.k)]
        return X[cols].mean(axis=1).to_numpy()


def _infl_columns(columns) -> list[str]:
    return [c for c in columns if c.startswith("infl_l")]


def build_models(feature_names: list[str], seed: int = 0) -> dict[str, BaseEstimator]:
    """Return the model zoo. 'AR' is the benchmark every other model is compared to."""
    infl_cols = _infl_columns(feature_names)
    n_lags_infl = len(infl_cols)
    tscv = TimeSeriesSplit(n_splits=5)

    ar = Pipeline(
        [
            ("select", ColumnTransformer([("infl", "passthrough", infl_cols)], remainder="drop")),
            ("ols", LinearRegression()),
        ]
    )

    return {
        "RandomWalk": RandomWalk(),
        f"Mean{min(4, n_lags_infl)}": RollingMean(k=min(4, n_lags_infl)),
        "AR": ar,
        "Ridge": make_pipeline(
            StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 30), cv=tscv)
        ),
        "Lasso": make_pipeline(
            StandardScaler(), LassoCV(alphas=40, cv=tscv, max_iter=20000, random_state=seed)
        ),
        "RandomForest": RandomForestRegressor(
            n_estimators=300,
            min_samples_leaf=5,
            max_features=0.5,
            random_state=seed,
            n_jobs=2,
        ),
        "GradientBoosting": GradientBoostingRegressor(
            n_estimators=200,
            learning_rate=0.03,
            max_depth=2,
            subsample=0.7,
            random_state=seed,
        ),
    }


BENCHMARK = "AR"

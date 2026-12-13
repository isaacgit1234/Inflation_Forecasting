import numpy as np
import pandas as pd
import pytest

from inflcast.demo import make_synthetic
from inflcast.models import build_models
from inflcast.nowcast import (
    build_features,
    daily_to_monthly,
    last_published_month,
    live_nowcast,
    training_table,
)


@pytest.fixture(scope="module")
def data():
    return make_synthetic(start="2003-01-02", end="2012-12-31", seed=1)


def _feat(data, as_of=None):
    return build_features(data["cpi"], data["unemp"], data["fedfunds"], data["bei"], data["oil"], as_of=as_of)


def test_release_rule_uses_one_month_lag(data):
    # May CPI is released mid-June: on June 10 the latest published month is April.
    assert last_published_month(data["cpi"], pd.Timestamp("2010-06-10")) == pd.Period("2010-04", "M")
    assert last_published_month(data["cpi"], pd.Timestamp("2010-06-15")) == pd.Period("2010-05", "M")
    assert last_published_month(data["cpi"], pd.Timestamp("2010-06-30")) == pd.Period("2010-05", "M")


def test_live_row_targets_first_unpublished_month(data):
    X, y = _feat(data, as_of=pd.Timestamp("2010-06-20"))
    assert X.index[-1] == pd.Period("2010-06", "M")
    assert np.isnan(y.iloc[-1])                       # unknown target
    # infl_l0 of the live row = inflation of the last published month (May)
    assert X["infl_l0"].iloc[-1] == pytest.approx(y.loc[pd.Period("2010-05", "M")])


def test_no_lookahead_when_data_after_as_of_is_corrupted(data):
    as_of = pd.Timestamp("2010-06-20")
    X1, _ = _feat(data, as_of)

    bad = {k: v.copy() for k, v in data.items()}
    for k in ("cpi", "unemp", "fedfunds", "bei", "oil"):
        bad[k].loc[bad[k].index > as_of] = 1e6
    X2, _ = _feat(bad, as_of)
    pd.testing.assert_frame_equal(X1, X2)


def test_month_to_date_average_uses_only_observed_days(data):
    d = data["bei"]
    full = daily_to_monthly(d)[pd.Period("2010-06", "M")]
    mtd = daily_to_monthly(d, pd.Timestamp("2010-06-10"))[pd.Period("2010-06", "M")]
    expected = d[(d.index >= "2010-06-01") & (d.index <= "2010-06-10")].mean()
    assert mtd == pytest.approx(expected)
    assert mtd != pytest.approx(full)


def test_nowcast_changes_within_a_month_but_not_the_published_inputs(data):
    """The point of design B: the same target month, new daily information, new forecast."""
    models = build_models(list(_feat(data, pd.Timestamp("2010-06-20"))[0].columns), seed=0)
    a = live_nowcast(data, {"Ridge": models["Ridge"]}, pd.Timestamp("2010-06-16"), min_train=30)
    b = live_nowcast(data, {"Ridge": models["Ridge"]}, pd.Timestamp("2010-06-29"), min_train=30)
    assert a.target_month == b.target_month == pd.Period("2010-06", "M")
    assert a.features["infl_l0"] == b.features["infl_l0"]        # published CPI unchanged
    assert a.features["bei"] != b.features["bei"]                # daily data moved
    assert a.predictions["Ridge"] != b.predictions["Ridge"]


def test_training_table_drops_incomplete_and_unknown_rows(data):
    X, y = _feat(data)
    Xt, yt = training_table(X, y)
    assert not Xt.isna().any().any() and not yt.isna().any()
    assert Xt.index.equals(yt.index)


def test_live_nowcast_requires_enough_history(data):
    models = build_models(list(_feat(data, pd.Timestamp("2010-06-20"))[0].columns))
    with pytest.raises(ValueError):
        live_nowcast(data, {"AR": models["AR"]}, pd.Timestamp("2010-06-20"), min_train=10_000)

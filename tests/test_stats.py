import numpy as np

from inflcast.stats import dm_test


def test_dm_identical_errors_not_significant():
    e = np.random.default_rng(0).normal(size=80)
    stat, p = dm_test(e, e)
    assert stat == 0.0 and p == 1.0


def test_dm_better_model_has_negative_stat_and_small_p():
    rng = np.random.default_rng(1)
    bench = rng.normal(scale=2.0, size=120)
    model = rng.normal(scale=1.0, size=120)
    stat, p = dm_test(model, bench)
    assert stat < 0
    assert p < 0.01


def test_dm_worse_model_has_positive_stat():
    rng = np.random.default_rng(2)
    bench = rng.normal(scale=1.0, size=120)
    model = rng.normal(scale=2.0, size=120)
    stat, _ = dm_test(model, bench)
    assert stat > 0

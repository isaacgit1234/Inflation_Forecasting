import pandas as pd

from inflcast.live import ML_MODELS, append_history, with_ml_average
from inflcast.nowcast import Nowcast


def _nc(day: str, pred: float) -> Nowcast:
    preds = {m: pred for m in ["RandomWalk", "AR", *ML_MODELS]}
    return Nowcast(
        as_of=pd.Timestamp(day),
        target_month=pd.Period("2024-06", "M"),
        last_published=pd.Period("2024-05", "M"),
        predictions=preds,
        features={"bei": 2.3},
        n_train=100,
    )


def test_ml_average_is_mean_of_the_four_models():
    p = {"RandomWalk": 0, "AR": 0, "Ridge": 1.0, "Lasso": 2.0, "RandomForest": 3.0, "GradientBoosting": 4.0}
    assert with_ml_average(p)["MLAvg"] == 2.5


def test_history_appends_and_same_day_rerun_replaces(tmp_path):
    f = tmp_path / "h.csv"
    append_history(f, _nc("2024-06-20", 2.0))
    append_history(f, _nc("2024-06-21", 2.5))
    h = append_history(f, _nc("2024-06-21", 3.0))     # re-run, same date
    assert list(h["as_of"]) == ["2024-06-20", "2024-06-21"]
    assert h.loc[h["as_of"] == "2024-06-21", "pred_AR"].iloc[0] == 3.0

"""Glue for the live/daily workflow: data loading and the nowcast history file."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .nowcast import Nowcast

ML_MODELS = ["Ridge", "Lasso", "RandomForest", "GradientBoosting"]


def load_data(demo: bool = False, cache_dir: str | Path = "data/cache") -> dict[str, pd.Series]:
    if demo:
        from .demo import make_synthetic

        return make_synthetic()
    from .fred import load_all

    return load_all(cache_dir=cache_dir)


def with_ml_average(preds: dict | pd.DataFrame):
    """Add an equal-weight average of the four ML models as 'MLAvg'."""
    if isinstance(preds, pd.DataFrame):
        out = preds.copy()
        out["MLAvg"] = out[ML_MODELS].mean(axis=1)
        return out
    out = dict(preds)
    out["MLAvg"] = sum(out[m] for m in ML_MODELS) / len(ML_MODELS)
    return out


def history_row(nc: Nowcast) -> dict:
    row = {
        "as_of": nc.as_of.strftime("%Y-%m-%d"),
        "target_month": str(nc.target_month),
        "last_published": str(nc.last_published),
        "n_train": nc.n_train,
    }
    row.update({f"pred_{k}": v for k, v in with_ml_average(nc.predictions).items()})
    row.update({f"feat_{k}": v for k, v in nc.features.items()})
    return row


def append_history(path: str | Path, nc: Nowcast) -> pd.DataFrame:
    """Add today's nowcast to the CSV. A re-run on the same date replaces that row."""
    path = Path(path)
    new = pd.DataFrame([history_row(nc)])
    if path.exists():
        old = pd.read_csv(path, dtype={"as_of": str})
        old = old[old["as_of"] != new["as_of"].iloc[0]]
        new = pd.concat([old, new], ignore_index=True)
    new = new.sort_values("as_of").reset_index(drop=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    new.to_csv(path, index=False)
    return new

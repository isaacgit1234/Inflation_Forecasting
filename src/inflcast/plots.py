"""Figures for the README / report."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

PALETTE = {
    "actual": "#222222",
    "AR": "#1f77b4",
    "RandomForest": "#d62728",
    "GradientBoosting": "#ff7f0e",
    "Ridge": "#2ca02c",
    "Lasso": "#9467bd",
}


def _x(index: pd.PeriodIndex):
    return index.to_timestamp()


def plot_forecasts(preds: pd.DataFrame, models: list[str], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(_x(preds.index), preds["actual"], color=PALETTE["actual"], lw=2, label="Actual")
    for m in models:
        ax.plot(_x(preds.index), preds[m], lw=1.3, label=m, color=PALETTE.get(m))
    ax.axhline(0, color="grey", lw=0.6)
    ax.set_ylabel("Annualised CPI inflation, % (next quarter)")
    ax.set_title("One-quarter-ahead inflation: out-of-sample forecasts vs actual")
    ax.legend(ncol=3, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_rmse(summary: pd.DataFrame, benchmark: str, path: Path) -> None:
    s = summary.sort_values("RMSE")
    fig, ax = plt.subplots(figsize=(8, 4))
    colors = ["#888888" if m == benchmark else "#4c78a8" for m in s["model"]]
    ax.barh(s["model"], s["RMSE"], color=colors)
    for y_pos, (v, p) in enumerate(zip(s["RMSE"], s["DM_pvalue"])):
        label = f"{v:.2f}" if np.isnan(p) else f"{v:.2f}  (DM p={p:.2f})"
        ax.text(v + 0.02, y_pos, label, va="center", fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Out-of-sample RMSE (percentage points)")
    ax.set_title(f"Forecast accuracy (grey = {benchmark} benchmark)")
    ax.set_xlim(0, s["RMSE"].max() * 1.35)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_cum_sq_error_diff(preds: pd.DataFrame, models: list[str], benchmark: str, path: Path) -> None:
    """Cumulative (benchmark squared error - model squared error).

    Rising line = model is beating the benchmark; falling = losing.
    """
    fig, ax = plt.subplots(figsize=(10, 4.5))
    eb = (preds["actual"] - preds[benchmark]) ** 2
    for m in models:
        em = (preds["actual"] - preds[m]) ** 2
        ax.plot(_x(preds.index), (eb - em).cumsum(), label=m, color=PALETTE.get(m), lw=1.6)
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_ylabel(f"Cumulative SSE advantage over {benchmark}")
    ax.set_title("Where does each model win or lose against the benchmark?")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_importance(importance: pd.Series, path: Path, title: str) -> None:
    s = importance.sort_values().tail(12)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.barh(s.index, s.values, color="#4c78a8")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)

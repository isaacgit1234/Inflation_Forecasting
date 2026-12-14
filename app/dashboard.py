"""Streamlit dashboard: latest inflation nowcast, how it moved this month, and backtest accuracy.

Run:  streamlit run app/dashboard.py
Reads files written by scripts/daily_nowcast.py and scripts/backtest_nowcast.py.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

RESULTS = Path(__file__).resolve().parents[1] / "results"
HISTORY = RESULTS / "nowcast_history.csv"
HISTORY_DEMO = RESULTS / "nowcast_history_DEMO.csv"
METRICS = RESULTS / "nowcast_metrics.csv"

st.set_page_config(page_title="US inflation nowcast", layout="wide")
st.title("US inflation nowcast")
st.caption(
    "Annualised month-on-month CPI inflation for the first month the BLS has not yet published. "
    "Inputs: published CPI, unemployment, fed funds, plus DAILY 10-year breakeven inflation and WTI oil "
    "(data: FRED, Federal Reserve Bank of St. Louis)."
)

path, demo = (HISTORY, False) if HISTORY.exists() else (HISTORY_DEMO, True)
if not path.exists():
    st.warning("No nowcast history yet. Run `python scripts/daily_nowcast.py` first.")
    st.stop()
if demo:
    st.error("DEMO MODE: this is SYNTHETIC data used to test the plumbing. It says nothing about the real economy.")

hist = pd.read_csv(path)
latest = hist.sort_values("as_of").iloc[-1]
pred_cols = [c for c in hist.columns if c.startswith("pred_")]
models = [c.removeprefix("pred_") for c in pred_cols]

# Headline model = lowest backtest RMSE if we have a backtest, otherwise the ML average.
headline = "MLAvg" if "MLAvg" in models else models[0]
if METRICS.exists():
    m = pd.read_csv(METRICS)
    m = m[m["model"].isin(models)]
    if not m.empty:
        headline = m.sort_values("RMSE").iloc[0]["model"]

c1, c2, c3, c4 = st.columns(4)
c1.metric(f"Nowcast for {latest['target_month']}", f"{latest[f'pred_{headline}']:.2f}%", help=f"model: {headline}")
c2.metric("As of", str(latest["as_of"]))
c3.metric("Last published CPI month", str(latest["last_published"]))
c4.metric("Training rows", int(latest["n_train"]))

st.subheader("All models, latest run")
st.dataframe(
    pd.DataFrame({"model": models, "nowcast (% annualised)": [latest[c] for c in pred_cols]}).set_index("model").round(2)
)

st.subheader(f"How the {latest['target_month']} nowcast moved day by day")
cur = hist[hist["target_month"] == latest["target_month"]].set_index("as_of")
if len(cur) < 2:
    st.info("Only one run for this target month so far. The path appears as the daily job keeps running.")
else:
    pick = st.multiselect("Models", models, default=[headline, "AR"] if "AR" in models else [headline])
    if pick:
        st.line_chart(cur[[f"pred_{p}" for p in pick]].rename(columns=lambda c: c.removeprefix("pred_")))
    st.line_chart(cur[["feat_bei"]].rename(columns={"feat_bei": "10y breakeven, month-to-date avg (%)"}))

st.subheader("Backtest accuracy")
if METRICS.exists():
    st.dataframe(pd.read_csv(METRICS).round(3).set_index("model"))
    fig = RESULTS / "figures" / "nowcast_forecasts.png"
    if fig.exists():
        st.image(str(fig))
else:
    st.info("Run `python scripts/backtest_nowcast.py` to see out-of-sample accuracy.")

st.caption(
    "Caveats: final-vintage data (revisions ignored), CPI release date approximated as the 15th, "
    "and live features use a partial-month average while training uses full months."
)

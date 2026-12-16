# inflcast: Can machine learning beat an AR model at forecasting US inflation?

A small, honest forecasting study. It compares econometric benchmarks (random walk, rolling mean, AR) with machine-learning models (ridge, lasso, random forest, gradient boosting) on US CPI inflation, using a strict pseudo out-of-sample design and a formal significance test.

**Part 1 headline (quarterly, 1985-2009):** the tree models have ~4-7% lower RMSE than the AR benchmark, but the difference is **not statistically significant** (Diebold-Mariano p = 0.11 for gradient boosting), and most of the gain comes from the 2008-09 collapse, not from everyday forecasting skill. Reporting that honestly is the point of the project.

**Part 2 headline (live monthly nowcast):** on real FRED data (2012-2026, n = 175), the ML models cut RMSE by 16-23% versus an AR benchmark, with significant Diebold-Mariano tests. The best models are penalised linear regressions, and an ablation shows the gain comes from the extra daily inputs, not from nonlinear ML: without the daily inputs the ML average is 3% worse than AR, and plain OLS with them matches the ML average.

## Problem

Predict annualised CPI inflation in quarter *t+1* using information available at the end of quarter *t*:
lags of inflation, GDP / income / M1 growth, unemployment, and the T-bill rate (13 features).

- Data: US quarterly macro data, 1959Q2-2009Q3, bundled with `statsmodels` (runs fully offline).
- Source: FRED, Federal Reserve Bank of St. Louis, and the Bureau of Labor Statistics (via the statsmodels dataset).
- Inflation is rebuilt from the CPI level: `400 * dlog(CPI)`.
- Forecast origins: 1985Q1-2009Q2 (98 forecasts).

## Method

| Step | Choice | Why |
|---|---|---|
| Validation | Expanding window, models re-estimated every quarter | Mimics real forecasting; no shuffled k-fold, which leaks the future in time series |
| Leakage control | Training rows limited to those whose target is already observed at the origin | Tested in `tests/test_evaluate.py` and `tests/test_features.py` |
| Hyperparameters | Ridge/Lasso penalty chosen by `TimeSeriesSplit` inside each training window; tree models use fixed, conservative settings | No tuning on the test period |
| Benchmark | AR(4) fitted by OLS | Hard to beat in inflation forecasting |
| Comparison | RMSE, MAE, relative RMSE, Diebold-Mariano test (Harvey-Leybourne-Newbold correction) | Lower RMSE alone does not prove a better model |

## Results (Part 1, h = 1 quarter)

Full out-of-sample period (1985Q1-2009Q2, n = 98):

| Model | RMSE | MAE | RMSE / AR | DM p-value |
|---|---|---|---|---|
| GradientBoosting | 2.31 | 1.42 | 0.93 | 0.11 |
| RandomForest | 2.39 | 1.42 | 0.96 | 0.33 |
| **AR(4) benchmark** | 2.49 | 1.48 | 1.00 | - |
| Mean4 | 2.50 | 1.55 | 1.00 | 0.92 |
| Ridge | 2.64 | 1.59 | 1.06 | 0.13 |
| Lasso | 2.67 | 1.53 | 1.07 | 0.18 |
| RandomWalk | 2.92 | 1.84 | 1.17 | 0.23 |

Excluding the 2008 crisis (origins up to 2007Q4, n = 92), the advantage shrinks: gradient boosting 0.96 of AR's RMSE (p = 0.37), random forest 0.98, lasso 0.99. The random walk is significantly worse than AR (p = 0.007).

![RMSE](results/figures/rmse.png)
![Forecasts](results/figures/forecasts.png)
![Cumulative advantage](results/figures/cum_sse_advantage.png)

## What Part 1 does and does not show

- **ML is not a clear winner here.** No ML model is significantly better than AR at the 5% level. With only 98 forecasts, the test also has low power, so "no significant difference" is not proof of "equal".
- **The tree models' gain is concentrated in 2008-09.** The cumulative-advantage plot is flat for two decades, then jumps. Trees average training outcomes, so they cannot predict extreme values; in a crash that shrinkage happens to help, while the linear models extrapolate and overshoot. That is damping, not insight into inflation.
- **Lasso/Ridge lose to plain AR.** With ~100-200 observations and 13 correlated features, extra regressors add estimation noise faster than signal.
- **Feature importance is descriptive.** Random-forest permutation importance ranks recent inflation lags highest, then the T-bill rate and GDP growth (`results/rf_permutation_importance.csv`). This says what the fitted model uses, not what causes inflation.

## Limitations (Part 1)

- Sample ends in 2009Q3 (the dataset bundled with statsmodels); it excludes the 2021-23 inflation surge. Part 2 addresses this with live data.
- Data are final-vintage, not real-time vintages, so revisions are ignored.
- Single horizon in the headline table (`--horizon` supports others); a small fixed hyperparameter set for trees.

## Part 2: live daily nowcast (FRED API)

The quarterly study above uses a frozen 2009 snapshot. Part 2 pulls live data from FRED and refreshes a forecast every day.

Data: FRED, Federal Reserve Bank of St. Louis (CPIAUCSL, UNRATE, FEDFUNDS, T10YIE, DCOILWTICO).

**What is forecast:** annualised month-on-month CPI inflation for the first month the BLS has *not yet published* (the "nowcast"). CPI is assumed to be released on the 15th of the following month.

**Why it changes daily:** CPI itself updates monthly, but two inputs are daily: the 10-year breakeven inflation rate and WTI oil. The nowcast uses their month-to-date averages, so it moves every day and jumps when a new CPI print arrives.

| Input | Frequency | Source (FRED id) |
|---|---|---|
| CPI (target and lags) | monthly | CPIAUCSL |
| Unemployment, fed funds | monthly | UNRATE, FEDFUNDS |
| 10y breakeven inflation | daily | T10YIE |
| WTI crude oil | daily | DCOILWTICO |

**Leakage control:** every input is truncated to what was known on the as-of date. `tests/test_nowcast.py` corrupts all data after the as-of date and checks the features do not change.

**Known approximations (read before trusting numbers):**
- Training uses full-month averages of the daily series; live nowcasts use a partial month, so early-month inputs are noisier than the training features.
- The release date is fixed at the 15th; the real BLS calendar varies.
- Final-vintage data, so later revisions are ignored. FRED's ALFRED archive would fix this.
- **Status:** unit-tested with mocked HTTP and synthetic data; the backtest below uses real FRED data (2012-01 to 2026-11, n = 175, expanding window).

### Part 2 results (monthly nowcast, annualised m/m %)

| Model | RMSE | MAE | RMSE / AR | DM p-value |
|---|---|---|---|---|
| MLAvg (average of 4 ML models) | 2.19 | 1.58 | 0.77 | <0.001 |
| Ridge | 2.19 | 1.61 | 0.77 | <0.001 |
| Lasso | 2.23 | 1.62 | 0.78 | <0.001 |
| GradientBoosting | 2.25 | 1.63 | 0.79 | 0.001 |
| RandomForest | 2.39 | 1.67 | 0.84 | 0.013 |
| **AR(3) benchmark** | 2.86 | 2.03 | 1.00 | - |
| RandomWalk | 3.26 | 2.32 | 1.14 | 0.079 |
| Mean3 | 3.40 | 2.47 | 1.19 | 0.014 |

The gain holds before and after March 2020 (MLAvg 0.78 of AR's RMSE before, 0.76 after).

**Read with care:**
- Ridge ties the ML average and beats both tree models. AR sees only past CPI, while the other models also see same-month oil and breakeven inflation, so the gain most likely comes from that extra information, not from nonlinear ML. `scripts/ablation_nowcast.py` tests this (results in `results/ablation_results.csv`): without the daily inputs no model beats AR (ML average 1.03 of AR's RMSE); adding them cuts every model's RMSE by 20 to 27%; plain OLS with all inputs (RMSE 2.18) is as good as the ML average (2.19). One seed, one test period, no multiple-comparison correction.
- The backtest uses full-month averages of the daily series, so it measures an end-of-month nowcast. Early-month live forecasts will be less accurate.
- Final-vintage data; no multiple-comparison correction across the 7 models.

```bash
# optional: free key from fred.stlouisfed.org (without it the public CSV route is used)
$env:FRED_API_KEY = "your_key"                      # PowerShell; never commit the key

python scripts/backtest_nowcast.py                  # real data, expanding window from 2012-01
python scripts/daily_nowcast.py                     # today's nowcast, appended to results/nowcast_history.csv
streamlit run app/dashboard.py                      # dashboard
python scripts/daily_nowcast.py --demo              # SYNTHETIC data, plumbing test only
python scripts/ablation_nowcast.py                  # ablation: with vs without daily inputs, writes results/ablation_results.csv
```

**Automation:** `.github/workflows/daily-nowcast.yml` runs the job every weekday at 09:30 Malaysia time on GitHub's servers and commits the updated history. Add the key under *Settings > Secrets and variables > Actions* as `FRED_API_KEY`.

## Run it (Part 1, quarterly study)

```bash
python -m venv .venv
.venv\Scripts\Activate.ps1              # Windows PowerShell
# source .venv/bin/activate             # macOS / Linux
pip install -r requirements.txt
pip install -e .
pytest                                  # 26 tests
python scripts/run_pipeline.py          # ~1.5 min; writes results/ and figures
python scripts/run_pipeline.py --horizon 4 --test-start 1990Q1
```

## Layout

```
src/inflcast/
  data.py       load + clean the macro panel
  features.py   lag features and target, no look-ahead
  models.py     naive / AR benchmarks and ML models (sklearn API)
  evaluate.py   expanding-window forecasting and metrics
  stats.py      Diebold-Mariano test
  plots.py      figures
  fred.py       FRED download with cache fallback
  nowcast.py    mixed-frequency features and live nowcast
  live.py       data loading and history file
  demo.py       SYNTHETIC data for tests only
scripts/        run_pipeline.py, backtest_nowcast.py, ablation_nowcast.py, daily_nowcast.py
app/dashboard.py
.github/workflows/daily-nowcast.yml
tests/          leakage, alignment and DM-test checks
results/        metrics CSVs, predictions, figures
```

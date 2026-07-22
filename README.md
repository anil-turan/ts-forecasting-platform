# Time Series Forecasting Platform

> Multi-model retail sales forecasting platform with walk-forward validation: classical SARIMA, LightGBM with lag features, and N-BEATS deep learning.

[![Python](https://img.shields.io/badge/python-3.11-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1-orange)](https://pytorch.org/)
[![LightGBM](https://img.shields.io/badge/LightGBM-4.0-green)](https://lightgbm.readthedocs.io/)
[![statsmodels](https://img.shields.io/badge/statsmodels-0.14-purple)](https://www.statsmodels.org/)

---

![Architecture](assets/architecture.png)

![Results](assets/results.png)

---

## Overview

This platform compares classical, ML, and deep learning forecasting approaches on daily retail sales data. The key differentiator is the **walk-forward validation framework** — instead of a single train/test split, models are evaluated across 8 expanding windows to simulate real deployment over time. That framework is what caught the actual headline finding below: **the model that wins on a single split is not the model that wins under walk-forward validation.**

| Model | Type | SMAPE (90-day, single split) |
|---|---|---|
| Seasonal Naive | Baseline | 13.4% |
| Drift | Baseline | 20.8% |
| SARIMA(1,1,1)(1,1,1,7) | Classical | 13.9% |
| **LightGBM** | ML | **12.0%** |
| N-BEATS | Deep Learning | 13.1% |

> **Primary metric: SMAPE** (Symmetric MAPE) — scale-independent and handles near-zero values gracefully.

### Walk-forward validation overturns the single-split winner (notebook 04)

LightGBM wins the single 90-day train/test split above, but under 8-fold walk-forward validation — the platform's own headline evaluation method — **Seasonal Naive beats it by a wide margin**:

| Model | Walk-forward SMAPE (8 folds, h=7) |
|---|---|
| **Seasonal Naive** | **5.86% ± 1.25%** |
| LightGBM | 11.57% ± 3.83% |

This is reported honestly rather than smoothed over: LightGBM's lag/rolling features most likely overfit the single 90-day window they were evaluated against, and don't generalise across the 8 expanding folds the way a simple weekly-seasonal baseline does. This is precisely the failure mode walk-forward validation exists to catch — a single split would not have revealed it. See notebook 04 for the full comparison.

### Conformal Prediction Intervals (notebook 05)

Every model above only outputs a point forecast. `src/uncertainty/` adds distribution-free prediction intervals — no normality assumption — evaluated through the same walk-forward loop, walked across the Dec 15–Jan 2 holiday demand spike baked into the generator:

| Method | Mean coverage (target 90%) | Mean interval width |
|---|---|---|
| Split conformal (Lei et al., 2018) | 88.6% | ±285 |
| Adaptive Conformal Inference / ACI (Gibbs & Candès, 2021) | 87.6% | ±276 |

Both hit close to the 90% target in aggregate. The finding worth reporting is narrower than "adaptive wins": on the holiday-spike fold both cover 71.4%, but ACI does it with a ~23% narrower interval (±188 vs ±244); on a later fold, ACI overreacts to a run of well-covered folds and undercovers *worse* than static (57.1% vs 71.4%). ACI targets good long-run average coverage under drift, not guaranteed coverage on any single fold — see notebook 05 for the full walkthrough.

### Forecast-Degradation Monitoring (notebook 06)

A conformal interval can still nominally "cover" a much worse forecast if it's simply wide enough. `src/monitoring/degradation.py` monitors the LightGBM forecaster's error level directly with **CUSUM** (Page, 1954) — a sequential change-detection control chart, run over the same real held-out test period in two scenarios:

| Window | Mean SMAPE | Max CUSUM S+ | Alarm | Detection delay |
|---|---|---|---|---|
| Baseline (walk-forward backtest, 210 out-of-sample points) | 11.67% | — | — | — |
| Control (real held-out data, untouched) | 12.02% | 2.40 (< h=5) | No | — |
| Shocked (same real data, 50% demand drop injected from day 41) | 40.25% | 230+ | **Yes** | 1 day |

The control window (ordinary forecast noise on real, unaltered data) never approaches the decision threshold; the shocked window (a synthetic demand-shock injected into the same real data, simulating e.g. a store closure) triggers the alarm the day *immediately after* the shift begins. The baseline came exclusively from genuine walk-forward out-of-sample errors on the training period — never from the monitored window itself. See notebook 06 for the full walkthrough.

---

## Project Structure

```
timeseries-forecasting-platform/
├── src/
│   ├── data/
│   │   └── generator.py           # Synthetic retail sales (trend + weekly/annual seasonality)
│   ├── features/
│   │   └── engineering.py         # Lag features, rolling stats, cyclical calendar encoding
│   ├── models/
│   │   ├── baseline.py            # Naive, SeasonalNaive, Drift
│   │   ├── statistical.py         # SARIMA via statsmodels + ADF/KPSS tests
│   │   ├── lightgbm_model.py      # LightGBM with recursive multi-step forecasting
│   │   └── nbeats.py              # N-BEATS (PyTorch) — from-scratch implementation
│   ├── evaluation/
│   │   └── metrics.py             # MAE, RMSE, MAPE, SMAPE, forecast plots
│   ├── backtesting/
│   │   └── walk_forward.py        # Expanding-window walk-forward validation
│   ├── uncertainty/
│   │   ├── conformal.py           # Split conformal + Adaptive Conformal Inference (ACI)
│   │   └── backtest.py            # Conformal intervals walked forward through the same folds
│   └── monitoring/
│       └── degradation.py         # CUSUM forecast-degradation detection (Page, 1954)
├── notebooks/
│   ├── 01_eda.ipynb                      # Decomposition, ADF/KPSS, ACF/PACF
│   ├── 02_classical_ml_models.ipynb      # Baselines → SARIMA → LightGBM
│   ├── 03_nbeats.ipynb                   # N-BEATS training + residual analysis
│   ├── 04_platform_evaluation.ipynb      # Walk-forward comparison + business summary
│   ├── 05_conformal_prediction.ipynb     # Static vs. adaptive conformal intervals, holiday spike
│   └── 06_degradation_monitoring.ipynb   # CUSUM: control vs synthetic demand-shock window
├── assets/
│   ├── architecture.png   # Pipeline + walk-forward diagram
│   └── results.png        # Forecast comparison + model metrics
└── tests/                 # 31 tests — data, models, backtesting, conformal intervals, CUSUM degradation
```

---

## Quick Start

```bash
pip install -e ".[dev]"
pytest tests/ -v
```

### Generate data and forecast

```python
from src.data.generator import generate_sales, get_single_store, train_test_split_ts
from src.models.lightgbm_model import train_lgbm, lgbm_recursive_forecast

df      = generate_sales(n_days=365*3, fraud_rate=0.02)
store   = get_single_store(df)
train, test = train_test_split_ts(store, test_days=90)

model = train_lgbm(train)
preds = lgbm_recursive_forecast(model, train, h=90)
```

### Walk-forward validation

```python
from src.backtesting.walk_forward import walk_forward_evaluate
from src.models.baseline import SeasonalNaiveForecaster

def sn_fn(train, h):
    return SeasonalNaiveForecaster(7).fit(train).predict(h)

result = walk_forward_evaluate(series, sn_fn, horizon=7, n_folds=8)
# {'SMAPE_mean': 5.86, 'SMAPE_std': 1.25, 'n_folds': 8, ...}
```

---

## Architecture Decisions

### Why Walk-Forward over Train/Test Split?

A single split only tests performance at one point in time. Walk-forward validation:
- Tests stability across multiple time periods
- Reveals if model performance degrades as training window grows
- Simulates real deployment where the model is retrained periodically
- Reports SMAPE ± std — capturing both average performance and variance

### Why LightGBM > SARIMA for Daily Retail?

| Aspect | SARIMA | LightGBM |
|---|---|---|
| Feature engineering | Limited (p,d,q,P,D,Q) | Rich: 20+ lag/rolling/calendar features |
| Non-linearity | Assumes linear | Handles interactions automatically |
| Fit time | ~60s (grid search) | ~3s |
| Interpretability | High (coefficients) | High (SHAP feature importance) |

This table compares the two models on modelling capability, not on validated accuracy — see the walk-forward finding above, where LightGBM's richer feature set did not translate into better out-of-sample generalisation than a plain seasonal baseline on this dataset.

### Why N-BEATS from Scratch?

N-BEATS (Oreshkin et al. 2020) uses a residual-connection stack of blocks — each block outputs a backcast (input reconstruction) and a forecast. Implementing it from scratch demonstrates understanding of the architecture beyond using a library wrapper.

---

## Feature Engineering

```
Lag features:    lag_1, lag_7, lag_14, lag_28
Rolling stats:   roll_mean_7/14/28, roll_std_7/14/28
Calendar:        dow_sin, dow_cos, month_sin, month_cos
Flags:           is_weekend, is_month_end, is_promo
```

All features are generated with `.shift(1)` before the rolling window to prevent look-ahead leakage.

---

## Tests

```
31 passed in ~7s
Coverage: generator 100% | features 100% | baseline 100% | nbeats 99% | walk_forward 88% |
          conformal 100% | backtest 97% | degradation 100%
```

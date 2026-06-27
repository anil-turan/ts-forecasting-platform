"""
Classical statistical forecasting models.

SARIMA(p,d,q)(P,D,Q,s) via statsmodels.
Auto-selection uses AIC grid search over a small parameter space
to keep runtime reasonable for the portfolio demo.
"""
from __future__ import annotations

import warnings
from itertools import product
from typing import Optional, Tuple

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller, kpss


def adf_test(series: pd.Series) -> dict:
    result = adfuller(series.dropna(), autolag="AIC")
    return {
        "adf_stat":  round(result[0], 4),
        "p_value":   round(result[1], 4),
        "stationary": result[1] < 0.05,
    }


def kpss_test(series: pd.Series) -> dict:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = kpss(series.dropna(), regression="c", nlags="auto")
    return {
        "kpss_stat":  round(result[0], 4),
        "p_value":    round(result[1], 4),
        "stationary": result[1] > 0.05,
    }


def fit_sarima(
    y_train: pd.Series,
    order: Tuple[int, int, int] = (1, 1, 1),
    seasonal_order: Tuple[int, int, int, int] = (1, 1, 1, 7),
    verbose: bool = False,
) -> SARIMAX:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = SARIMAX(
            y_train,
            order=order,
            seasonal_order=seasonal_order,
            enforce_stationarity=False,
            enforce_invertibility=False,
        )
        fit = model.fit(disp=verbose)
    return fit


def auto_sarima(
    y_train: pd.Series,
    p_vals: list = [0, 1],
    d_vals: list = [1],
    q_vals: list = [0, 1],
    seasonal_period: int = 7,
    verbose: bool = True,
) -> Tuple[SARIMAX, dict]:
    best_aic, best_fit, best_order = np.inf, None, None
    candidates = list(product(p_vals, d_vals, q_vals))
    for p, d, q in candidates:
        try:
            fit = fit_sarima(y_train, order=(p, d, q),
                             seasonal_order=(1, 1, 1, seasonal_period))
            if fit.aic < best_aic:
                best_aic, best_fit = fit.aic, fit
                best_order = {"order": (p,d,q), "seasonal": (1,1,1,seasonal_period)}
        except Exception:
            continue
    if verbose and best_order:
        print(f"Best SARIMA order: {best_order}  AIC={best_aic:.1f}")
    return best_fit, best_order


def sarima_forecast(fit, h: int) -> np.ndarray:
    fc = fit.forecast(steps=h)
    return np.maximum(fc.values, 0)

"""
Walk-forward (expanding window) validation framework.

The differentiator for this project: instead of a single train/test split,
we simulate how a model would perform if deployed at multiple points in time.

  |--- train ---|--- val ---|
  |------ train ------|--- val ---|
  |--------- train ---------|--- val ---|

Each fold:
  1. Fit model on everything up to cut-off date
  2. Forecast h steps ahead
  3. Measure error on the held-out horizon

This gives a realistic estimate of production performance because it
respects temporal ordering and tests stability across multiple periods.
"""
from __future__ import annotations

from typing import Callable, Dict, List

import numpy as np
import pandas as pd

from src.evaluation.metrics import evaluate_forecast, smape


def expanding_fold_cuts(n: int, min_train_size: int, horizon: int, n_folds: int) -> List[int]:
    """Cut indices for expanding-window folds, shared by walk-forward
    evaluation and the conformal backtest (src/uncertainty/backtest.py)."""
    step = max(1, (n - min_train_size - horizon) // n_folds)
    cuts = []
    for fold in range(n_folds):
        cut = min_train_size + fold * step
        if cut + horizon > n:
            break
        cuts.append(cut)
    return cuts


def walk_forward_evaluate(
    series: pd.Series,
    forecast_fn: Callable[[pd.Series, int], np.ndarray],
    horizon: int = 7,
    n_folds: int = 8,
    min_train_size: int = 90,
    model_name: str = "Model",
) -> Dict:
    """
    Run walk-forward validation.

    Args:
        series:       full time series (train + test)
        forecast_fn:  callable(train_series, horizon) → np.ndarray of length horizon
        horizon:      forecast horizon in days
        n_folds:      number of evaluation windows
        min_train_size: minimum training observations before first fold

    Returns:
        dict with per-fold metrics and aggregate statistics
    """
    n = len(series)
    fold_results = []

    cuts = expanding_fold_cuts(n, min_train_size, horizon, n_folds)

    for fold, cut in enumerate(cuts):
        train = series.iloc[:cut]
        actual = series.iloc[cut : cut + horizon].values

        try:
            preds = forecast_fn(train, horizon)
            preds = np.maximum(preds[:horizon], 0)
        except Exception as e:
            print(f"  Fold {fold+1} failed: {e}")
            continue

        fold_results.append({
            "fold":      fold + 1,
            "cut_date":  str(series.index[cut].date()),
            "train_n":   len(train),
            **evaluate_forecast(actual, preds, model_name),
        })

    if not fold_results:
        return {"model": model_name, "error": "All folds failed"}

    smapes = [r["SMAPE"] for r in fold_results]
    maes   = [r["MAE"]   for r in fold_results]

    return {
        "model":        model_name,
        "n_folds":      len(fold_results),
        "SMAPE_mean":   round(np.mean(smapes), 2),
        "SMAPE_std":    round(np.std(smapes),  2),
        "MAE_mean":     round(np.mean(maes),   2),
        "fold_results": fold_results,
    }


def compare_models_wfv(
    series: pd.Series,
    model_fns: Dict[str, Callable],
    horizon: int = 7,
    n_folds: int = 8,
    min_train_size: int = 90,
) -> List[Dict]:
    results = []
    for name, fn in model_fns.items():
        print(f"  Evaluating: {name}...")
        r = walk_forward_evaluate(series, fn, horizon, n_folds, min_train_size, name)
        results.append(r)
        print(f"    SMAPE: {r.get('SMAPE_mean','N/A')} ± {r.get('SMAPE_std','N/A')}")
    return results

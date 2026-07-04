"""
Conformal prediction intervals evaluated through the same expanding-window
walk-forward loop as `src/backtesting/walk_forward.py`.

At each fold, the interval half-width is calibrated from the pool of
absolute one-step residuals accumulated from *all previous* folds (never
the current or future ones, preserving temporal ordering), then the
actual horizon values are checked against [pred-width, pred+width] to
get an empirical coverage rate. The first fold has no calibration data
yet and is skipped for interval purposes -- it still contributes
residuals to the pool for fold 2 onward.
"""
from __future__ import annotations

from typing import Callable, Dict, List

import numpy as np
import pandas as pd

from src.backtesting.walk_forward import expanding_fold_cuts
from src.uncertainty.conformal import AdaptiveConformalInterval, split_conformal_width


def conformal_walk_forward(
    series: pd.Series,
    forecast_fn: Callable[[pd.Series, int], np.ndarray],
    horizon: int = 7,
    n_folds: int = 12,
    min_train_size: int = 180,
    alpha: float = 0.1,
    adaptive: bool = False,
    gamma: float = 0.02,
) -> Dict:
    """
    Args:
        series:        full time series (train + test)
        forecast_fn:   callable(train_series, horizon) -> np.ndarray of length horizon
        horizon:       forecast horizon in days
        n_folds:       number of evaluation windows
        min_train_size: minimum training observations before first fold
        alpha:         target miscoverage rate (0.1 -> 90% target coverage)
        adaptive:      use Adaptive Conformal Inference instead of static split conformal
        gamma:         ACI learning rate (ignored if adaptive=False)

    Returns:
        dict with per-fold width/coverage and aggregate mean coverage/width.
        `mean_coverage` close to `target_coverage` means the intervals are
        well-calibrated; well below it means they're too narrow (miscalibrated).
    """
    n = len(series)
    cuts = expanding_fold_cuts(n, min_train_size, horizon, n_folds)

    aci = AdaptiveConformalInterval(alpha=alpha, gamma=gamma) if adaptive else None
    residual_pool: List[float] = []
    fold_results: List[Dict] = []

    for fold, cut in enumerate(cuts):
        train = series.iloc[:cut]
        actual = series.iloc[cut : cut + horizon].values
        preds = np.maximum(forecast_fn(train, horizon)[:horizon], 0)

        if residual_pool:
            width = aci.width(residual_pool) if adaptive else split_conformal_width(
                residual_pool, alpha=alpha
            )
            lower = np.maximum(preds - width, 0)
            upper = preds + width
            covered = (actual >= lower) & (actual <= upper)
            coverage = float(covered.mean())

            if adaptive:
                for c in covered:
                    aci.update(bool(c))

            fold_results.append(
                {
                    "fold": fold + 1,
                    "cut_date": str(series.index[cut].date()),
                    "width": round(width, 2),
                    "coverage": round(coverage, 3),
                    "alpha_t": round(aci.alpha_t, 4) if adaptive else alpha,
                }
            )

        residual_pool.extend(np.abs(actual - preds).tolist())

    if not fold_results:
        return {"alpha": alpha, "adaptive": adaptive, "error": "No fold had calibration data"}

    mean_coverage = float(np.mean([f["coverage"] for f in fold_results]))
    mean_width = float(np.mean([f["width"] for f in fold_results]))

    return {
        "alpha": alpha,
        "adaptive": adaptive,
        "target_coverage": round(1 - alpha, 3),
        "mean_coverage": round(mean_coverage, 3),
        "mean_width": round(mean_width, 2),
        "n_folds": len(fold_results),
        "fold_results": fold_results,
    }

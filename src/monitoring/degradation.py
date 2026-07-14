"""
Forecast-degradation monitoring via CUSUM (cumulative sum control chart).

Notebook 05 asked "are the prediction intervals well-calibrated at any given
moment?" (conformal coverage). This asks a different, complementary
question: "has the model's forecast error *systematically shifted* away
from what backtesting led us to expect?" -- the kind of regime change
(demand shock, supply disruption, a competitor opening next door) no
walk-forward backtest run once at training time can see coming.

CUSUM (Page, 1954, "Continuous Inspection Schemes") is the classic
sequential change-detection tool for exactly this: it accumulates small,
sustained deviations from a baseline that a single-point threshold check
would miss, while resetting on transient one-off swings. Unlike this
portfolio's other drift tools (PSI/KS, used for tabular feature and RAG
retrieval-confidence drift), CUSUM is designed for a *sequential* signal
(per-day forecast error), which is the natural fit for monitoring a
deployed forecaster day over day rather than comparing two static windows.

Two one-sided sums are tracked per step:
    S+ detects a sustained INCREASE in error (the case that matters here --
       the model is getting worse)
    S- detects a sustained DECREASE (kept for a complete two-sided chart,
       e.g. flags if a model starts doing suspiciously well -- often a sign
       of a data pipeline bug, not genuine improvement)
An alarm fires the first time either sum exceeds the decision threshold h.
"""
from __future__ import annotations

import numpy as np


def per_step_smape(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """SMAPE evaluated per time step (not averaged), for use as a CUSUM input series."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    num = np.abs(y_true - y_pred)
    den = (np.abs(y_true) + np.abs(y_pred)) / 2 + eps
    return num / den * 100


def cusum(
    errors: np.ndarray,
    baseline_mean: float,
    baseline_std: float,
    k: float = 0.5,
    h: float = 5.0,
) -> dict:
    """Two-sided CUSUM control chart over a per-step error series.

    Args:
        errors: per-step error series to monitor (e.g. per_step_smape output).
        baseline_mean, baseline_std: established from a period known to be
            in-control (e.g. pooled walk-forward backtest errors), NOT from
            `errors` itself.
        k: allowance, in baseline standard deviations -- how large a
            deviation to tolerate before it starts accumulating. 0.5 is the
            standard choice for detecting a ~1-sigma sustained shift.
        h: decision threshold, in baseline standard deviations. 4-5 is the
            standard choice trading detection delay against false alarms.

    Returns:
        dict with the running S+/S- arrays and the first index (if any)
        where an alarm fires.
    """
    errors = np.asarray(errors, dtype=float)
    z = (errors - baseline_mean) / baseline_std

    s_pos = np.zeros(len(z))
    s_neg = np.zeros(len(z))
    for i, zi in enumerate(z):
        prev_pos = s_pos[i - 1] if i > 0 else 0.0
        prev_neg = s_neg[i - 1] if i > 0 else 0.0
        s_pos[i] = max(0.0, prev_pos + zi - k)
        s_neg[i] = max(0.0, prev_neg - zi - k)

    alarm_mask = (s_pos > h) | (s_neg > h)
    alarm_index = int(np.argmax(alarm_mask)) if alarm_mask.any() else None

    return {
        "s_pos": s_pos,
        "s_neg": s_neg,
        "alarm": alarm_index is not None,
        "alarm_index": alarm_index,
        "k": k,
        "h": h,
    }


def baseline_from_errors(errors: np.ndarray) -> tuple[float, float]:
    """Mean/std of a known-in-control error series, for use as CUSUM's baseline."""
    errors = np.asarray(errors, dtype=float)
    return float(errors.mean()), float(errors.std())

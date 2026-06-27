"""
Forecasting evaluation metrics.

Primary metric: SMAPE (Symmetric MAPE) — scale-independent, handles near-zero values.
Also reports: MAE, RMSE, MAPE, and coverage of prediction intervals.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from typing import Dict, List


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mape(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-8) -> float:
    return float(np.mean(np.abs((y_true - y_pred) / (np.abs(y_true) + eps))) * 100)


def smape(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-8) -> float:
    num = np.abs(y_true - y_pred)
    den = (np.abs(y_true) + np.abs(y_pred)) / 2 + eps
    return float(np.mean(num / den) * 100)


def evaluate_forecast(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str = "Model",
) -> Dict[str, float]:
    return {
        "model":  model_name,
        "MAE":    round(mae(y_true, y_pred),  2),
        "RMSE":   round(rmse(y_true, y_pred), 2),
        "MAPE":   round(mape(y_true, y_pred), 2),
        "SMAPE":  round(smape(y_true, y_pred), 2),
    }


def plot_forecast(
    y_train: pd.Series,
    y_test: pd.Series,
    forecasts: Dict[str, np.ndarray],
    title: str = "Forecast Comparison",
    n_train_show: int = 90,
    save_path: str | None = None,
) -> None:
    fig, ax = plt.subplots(figsize=(14, 6))
    fig.patch.set_facecolor('#0f172a')
    ax.set_facecolor('#1e293b')
    for spine in ax.spines.values():
        spine.set_edgecolor('#334155')
    ax.tick_params(colors='#94a3b8')

    ax.plot(y_train.index[-n_train_show:], y_train.values[-n_train_show:],
            color='#64748b', lw=1.5, label='Historical', alpha=0.8)
    ax.plot(y_test.index, y_test.values,
            color='#f1f5f9', lw=2, label='Actual', zorder=5)

    colours = ['#0f766e', '#7c3aed', '#dc2626', '#b45309', '#0369a1']
    for i, (name, preds) in enumerate(forecasts.items()):
        ax.plot(y_test.index, preds, color=colours[i % len(colours)],
                lw=2, ls='--', label=name, alpha=0.9)

    ax.set_xlabel('Date', color='#94a3b8')
    ax.set_ylabel('Sales', color='#94a3b8')
    ax.set_title(title, color='#f1f5f9', fontsize=13, fontweight='bold')
    ax.legend(facecolor='#1e293b', edgecolor='#334155', labelcolor='#f1f5f9')
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='#0f172a')
    plt.show()


def plot_model_comparison(
    results: List[Dict],
    metric: str = "SMAPE",
    save_path: str | None = None,
) -> None:
    names  = [r["model"] for r in results]
    scores = [r[metric]  for r in results]
    colours = ['#dc2626' if s == min(scores) else '#475569' for s in scores]

    fig, ax = plt.subplots(figsize=(10, 5))
    fig.patch.set_facecolor('#0f172a')
    ax.set_facecolor('#1e293b')
    for spine in ax.spines.values():
        spine.set_edgecolor('#334155')
    ax.tick_params(colors='#94a3b8')

    bars = ax.barh(names, scores, color=colours, alpha=0.85)
    for bar, val in zip(bars, scores):
        ax.text(bar.get_width() + 0.05, bar.get_y() + bar.get_height() / 2,
                f'{val:.2f}%', va='center', color='#f1f5f9', fontsize=10)

    ax.set_xlabel(f'{metric} (%)', color='#94a3b8')
    ax.set_title(f'Model Comparison — {metric} (lower is better)',
                 color='#f1f5f9', fontweight='bold')
    ax.invert_yaxis()
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='#0f172a')
    plt.show()

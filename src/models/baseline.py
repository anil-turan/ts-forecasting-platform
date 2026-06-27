"""
Naive baseline forecasters.

Always validate ML/DL models against these — if your fancy model
can't beat a seasonal naive baseline, something is wrong.

  - NaiveForecaster:        forecast = last observed value
  - SeasonalNaiveForecaster: forecast = value from same day last season (period=7 for weekly)
  - DriftForecaster:        forecast = last value + average daily change
"""
from __future__ import annotations

import numpy as np
import pandas as pd


class NaiveForecaster:
    def fit(self, y: pd.Series) -> "NaiveForecaster":
        self._last = y.iloc[-1]
        return self

    def predict(self, h: int) -> np.ndarray:
        return np.full(h, self._last)


class SeasonalNaiveForecaster:
    def __init__(self, period: int = 7):
        self.period = period

    def fit(self, y: pd.Series) -> "SeasonalNaiveForecaster":
        self._season = y.values[-self.period:]
        return self

    def predict(self, h: int) -> np.ndarray:
        reps = (h // self.period) + 1
        return np.tile(self._season, reps)[:h]


class DriftForecaster:
    def fit(self, y: pd.Series) -> "DriftForecaster":
        self._last  = y.iloc[-1]
        self._drift = (y.iloc[-1] - y.iloc[0]) / (len(y) - 1)
        return self

    def predict(self, h: int) -> np.ndarray:
        return self._last + self._drift * np.arange(1, h + 1)

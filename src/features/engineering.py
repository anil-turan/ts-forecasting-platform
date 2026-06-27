"""
Time series feature engineering for ML models (LightGBM etc.).

Generates:
  - Lag features: sales at t-1, t-7, t-14, t-28
  - Rolling statistics: mean/std over 7, 14, 28-day windows
  - Cyclical encoding: day-of-week and month as sin/cos pairs
  - Calendar flags: is_weekend, is_month_start, is_month_end

All features are generated BEFORE the train/test split and then
sliced — this avoids any look-ahead leakage from rolling windows.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


LAG_DAYS    = [1, 7, 14, 28]
WINDOW_DAYS = [7, 14, 28]


def add_lag_features(df: pd.DataFrame, target: str = "sales") -> pd.DataFrame:
    df = df.copy()
    for lag in LAG_DAYS:
        df[f"lag_{lag}"] = df[target].shift(lag)
    return df


def add_rolling_features(df: pd.DataFrame, target: str = "sales") -> pd.DataFrame:
    df = df.copy()
    for w in WINDOW_DAYS:
        df[f"roll_mean_{w}"] = df[target].shift(1).rolling(w).mean()
        df[f"roll_std_{w}"]  = df[target].shift(1).rolling(w).std()
    return df


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    idx = pd.DatetimeIndex(df.index)

    df["dow"]          = idx.dayofweek
    df["dow_sin"]      = np.sin(2 * np.pi * idx.dayofweek / 7)
    df["dow_cos"]      = np.cos(2 * np.pi * idx.dayofweek / 7)
    df["month_sin"]    = np.sin(2 * np.pi * idx.month / 12)
    df["month_cos"]    = np.cos(2 * np.pi * idx.month / 12)
    df["is_weekend"]   = (idx.dayofweek >= 5).astype(int)
    df["is_month_end"] = idx.is_month_end.astype(int)
    df["day_of_year"]  = idx.day_of_year
    df["week_of_year"] = idx.isocalendar().week.astype(int)
    return df


def build_feature_matrix(
    df: pd.DataFrame,
    target: str = "sales",
    drop_na: bool = True,
) -> pd.DataFrame:
    df = add_lag_features(df, target)
    df = add_rolling_features(df, target)
    df = add_calendar_features(df)
    if drop_na:
        df = df.dropna()
    return df


FEATURE_COLS = (
    [f"lag_{l}" for l in LAG_DAYS]
    + [f"roll_mean_{w}" for w in WINDOW_DAYS]
    + [f"roll_std_{w}"  for w in WINDOW_DAYS]
    + ["dow_sin", "dow_cos", "month_sin", "month_cos",
       "is_weekend", "is_month_end", "day_of_year", "is_promo"]
)

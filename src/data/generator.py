"""
Synthetic retail sales data generator.

Generates daily sales for multiple stores with realistic patterns:
  - Long-term trend (linear + logistic growth)
  - Weekly seasonality (weekends peak)
  - Annual seasonality (Christmas, summer, Easter)
  - Promotional uplift (random promo events)
  - Gaussian noise

This mimics Kaggle Store Sales / M5 datasets without requiring a download.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Optional


def generate_sales(
    n_days: int = 365 * 3,
    n_stores: int = 3,
    seed: int = 42,
    start_date: str = "2021-01-01",
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start_date, periods=n_days, freq="D")
    t = np.arange(n_days)

    records = []
    for store_id in range(1, n_stores + 1):
        # Base trend — linear growth with store-specific slope
        base_level = rng.uniform(800, 1500)
        trend_slope = rng.uniform(0.05, 0.25)
        trend = base_level + trend_slope * t

        # Weekly seasonality — weekend boost
        dow = np.array([d.dayofweek for d in dates])
        weekly = np.where(dow >= 5, rng.uniform(1.15, 1.30), 1.0)

        # Annual seasonality via Fourier terms
        annual = (
            1.0
            + 0.12 * np.sin(2 * np.pi * t / 365.25)
            + 0.08 * np.cos(2 * np.pi * t / 365.25)
            + 0.05 * np.sin(4 * np.pi * t / 365.25)
        )

        # Christmas spike (Dec 15 – Jan 2)
        month = np.array([d.month for d in dates])
        day   = np.array([d.day for d in dates])
        xmas  = np.where((month == 12) & (day >= 15), 1.35, 1.0)
        xmas  = np.where((month == 1)  & (day <= 2),  1.20, xmas)

        # Random promotional events (~8% of days)
        promo = np.where(rng.random(n_days) < 0.08, rng.uniform(1.1, 1.25, n_days), 1.0)

        # Noise
        noise = rng.normal(0, 0.04, n_days)

        sales = trend * weekly * annual * xmas * promo * (1 + noise)
        sales = np.clip(sales, 0, None).round(2)

        df_store = pd.DataFrame({
            "date":     dates,
            "store_id": store_id,
            "sales":    sales,
            "is_promo": (promo > 1.0).astype(int),
            "day_of_week": dow,
            "month": month,
        })
        records.append(df_store)

    df = pd.concat(records, ignore_index=True).sort_values(["store_id", "date"])
    df = df.reset_index(drop=True)
    return df


def get_single_store(df: pd.DataFrame, store_id: int = 1) -> pd.DataFrame:
    return (
        df[df["store_id"] == store_id]
        .set_index("date")
        .drop(columns="store_id")
        .sort_index()
    )


def train_test_split_ts(
    df: pd.DataFrame,
    test_days: int = 90,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    split = df.index[-test_days]
    return df[df.index < split], df[df.index >= split]

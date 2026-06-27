"""
LightGBM forecaster with lag and rolling features.

Converts the time series forecasting problem into a supervised regression:
  - Features: lag_1, lag_7, lag_14, lag_28, rolling_mean_7/14/28, calendar
  - Target:   sales at time t

For multi-step (h-step) forecasting we use a recursive strategy:
  predict t+1 → append to history → predict t+2 → ...
  This accumulates error but avoids needing h separate models.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import mean_absolute_error

from src.features.engineering import build_feature_matrix, FEATURE_COLS


def train_lgbm(
    df_train: pd.DataFrame,
    target: str = "sales",
    n_estimators: int = 500,
    learning_rate: float = 0.05,
    num_leaves: int = 31,
    seed: int = 42,
) -> lgb.LGBMRegressor:
    df_feat = build_feature_matrix(df_train, target=target)
    available = [c for c in FEATURE_COLS if c in df_feat.columns]

    X = df_feat[available]
    y = df_feat[target]

    model = lgb.LGBMRegressor(
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        num_leaves=num_leaves,
        random_state=seed,
        n_jobs=-1,
        verbose=-1,
    )
    model.fit(X, y)
    return model


def lgbm_recursive_forecast(
    model: lgb.LGBMRegressor,
    history: pd.DataFrame,
    h: int,
    target: str = "sales",
) -> np.ndarray:
    preds = []
    buf = history.copy()

    for _ in range(h):
        feat_df = build_feature_matrix(buf, target=target, drop_na=False)
        available = [c for c in FEATURE_COLS if c in feat_df.columns]
        last_row = feat_df[available].iloc[[-1]]
        p = float(model.predict(last_row)[0])
        p = max(p, 0)
        preds.append(p)

        # append predicted value to history for next step
        next_date = buf.index[-1] + pd.Timedelta(days=1)
        new_row = buf.iloc[[-1]].copy()
        new_row.index = [next_date]
        new_row[target] = p
        new_row["day_of_week"] = next_date.dayofweek
        new_row["month"]       = next_date.month
        buf = pd.concat([buf, new_row])

    return np.array(preds)

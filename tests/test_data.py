"""Tests for data generation and feature engineering."""
import numpy as np
import pandas as pd
import pytest

from src.data.generator import generate_sales, get_single_store, train_test_split_ts
from src.features.engineering import build_feature_matrix, FEATURE_COLS


def test_generate_sales_shape():
    df = generate_sales(n_days=100, n_stores=2)
    assert len(df) == 200
    assert "sales" in df.columns
    assert "store_id" in df.columns


def test_sales_non_negative():
    df = generate_sales(n_days=200)
    assert (df["sales"] >= 0).all()


def test_single_store_index():
    df = generate_sales(n_days=100, n_stores=2)
    store = get_single_store(df, store_id=1)
    assert isinstance(store.index, pd.DatetimeIndex)
    assert len(store) == 100


def test_train_test_split():
    df = generate_sales(n_days=200)
    store = get_single_store(df)
    train, test = train_test_split_ts(store, test_days=30)
    assert len(test) == 30
    assert len(train) == 170
    assert train.index.max() < test.index.min()


def test_feature_matrix_no_leakage():
    df = generate_sales(n_days=200)
    store = get_single_store(df)
    feat = build_feature_matrix(store, drop_na=True)
    # Lag_1 should be the previous day's sales — not the same day
    assert not (feat["lag_1"] == feat["sales"]).all()


def test_feature_cols_present():
    df = generate_sales(n_days=200)
    store = get_single_store(df)
    feat = build_feature_matrix(store, drop_na=True)
    for col in ["lag_1", "lag_7", "roll_mean_7", "dow_sin", "is_weekend"]:
        assert col in feat.columns

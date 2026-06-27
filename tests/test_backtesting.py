"""Tests for walk-forward validation."""
import numpy as np
import pandas as pd
import pytest

from src.data.generator import generate_sales, get_single_store
from src.models.baseline import SeasonalNaiveForecaster
from src.backtesting.walk_forward import walk_forward_evaluate, compare_models_wfv


@pytest.fixture(scope="module")
def series():
    df = generate_sales(n_days=300, seed=1)
    return get_single_store(df)["sales"]


def seasonal_naive_fn(train, h):
    model = SeasonalNaiveForecaster(period=7).fit(train)
    return model.predict(h)


def test_walk_forward_returns_dict(series):
    result = walk_forward_evaluate(
        series, seasonal_naive_fn, horizon=7, n_folds=3, min_train_size=90
    )
    assert "SMAPE_mean" in result
    assert "fold_results" in result
    assert result["n_folds"] <= 3


def test_walk_forward_smape_reasonable(series):
    result = walk_forward_evaluate(
        series, seasonal_naive_fn, horizon=7, n_folds=4, min_train_size=90
    )
    assert 0 < result["SMAPE_mean"] < 50


def test_compare_models(series):
    fns = {
        "SeasonalNaive": seasonal_naive_fn,
    }
    results = compare_models_wfv(series, fns, horizon=7, n_folds=3, min_train_size=90)
    assert len(results) == 1
    assert results[0]["model"] == "SeasonalNaive"

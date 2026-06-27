"""Tests for forecasting models and metrics."""
import numpy as np
import pandas as pd
import pytest

from src.data.generator import generate_sales, get_single_store, train_test_split_ts
from src.models.baseline import NaiveForecaster, SeasonalNaiveForecaster, DriftForecaster
from src.models.nbeats import train_nbeats, nbeats_forecast
from src.evaluation.metrics import mae, rmse, smape, evaluate_forecast


@pytest.fixture(scope="module")
def store_series():
    df = generate_sales(n_days=300, seed=0)
    return get_single_store(df)["sales"]


def test_naive_forecaster(store_series):
    train, test = store_series.iloc[:-30], store_series.iloc[-30:]
    model = NaiveForecaster().fit(train)
    preds = model.predict(30)
    assert len(preds) == 30
    assert (preds == train.iloc[-1]).all()


def test_seasonal_naive(store_series):
    train = store_series.iloc[:-14]
    model = SeasonalNaiveForecaster(period=7).fit(train)
    preds = model.predict(14)
    assert len(preds) == 14
    assert (preds >= 0).all()


def test_drift_forecaster(store_series):
    train = store_series.iloc[:-7]
    model = DriftForecaster().fit(train)
    preds = model.predict(7)
    assert len(preds) == 7


def test_smape_perfect():
    y = np.array([100.0, 200.0, 300.0])
    assert smape(y, y) < 1e-6


def test_smape_range():
    y_true = np.array([100.0, 150.0, 200.0])
    y_pred = np.array([110.0, 140.0, 210.0])
    s = smape(y_true, y_pred)
    assert 0 < s < 20


def test_evaluate_forecast_keys(store_series):
    y = store_series.values[-30:]
    p = y * 1.05
    result = evaluate_forecast(y, p, "TestModel")
    for key in ("model", "MAE", "RMSE", "MAPE", "SMAPE"):
        assert key in result


def test_nbeats_output_shape():
    series = np.random.rand(200).astype(np.float32) * 1000 + 500
    model, mu, sigma = train_nbeats(series, input_size=14, horizon=7, epochs=5, verbose=False)
    preds = nbeats_forecast(model, series, mu, sigma, input_size=14, horizon=7)
    assert len(preds) == 7
    assert (preds >= 0).all()

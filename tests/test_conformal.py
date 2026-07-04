"""Tests for conformal prediction intervals and the conformal walk-forward backtest."""
import numpy as np
import pytest

from src.data.generator import generate_sales, get_single_store
from src.uncertainty.conformal import AdaptiveConformalInterval, split_conformal_width
from src.uncertainty.backtest import conformal_walk_forward


def test_split_conformal_width_empty_is_zero():
    assert split_conformal_width(np.array([]), alpha=0.1) == 0.0


def test_split_conformal_width_matches_finite_sample_quantile():
    residuals = np.arange(1, 11)  # 1..10
    # n=10, alpha=0.1 -> q_level = ceil(11*0.9)/10 = ceil(9.9)/10 = 10/10 = 1.0 -> max residual
    width = split_conformal_width(residuals, alpha=0.1)
    assert width == 10.0


def test_split_conformal_empirical_coverage_close_to_nominal():
    rng = np.random.default_rng(0)
    alpha = 0.1
    calib_residuals = rng.normal(0, 1, size=2000)
    width = split_conformal_width(calib_residuals, alpha=alpha)

    fresh_residuals = rng.normal(0, 1, size=5000)
    coverage = np.mean(np.abs(fresh_residuals) <= width)
    assert abs(coverage - (1 - alpha)) < 0.03


def test_aci_widens_after_miss_and_narrows_after_hit():
    aci = AdaptiveConformalInterval(alpha=0.1, gamma=0.05)
    start = aci.alpha_t

    aci.update(covered=False)
    assert aci.alpha_t < start  # lower alpha_t -> higher quantile level -> wider interval

    aci2 = AdaptiveConformalInterval(alpha=0.1, gamma=0.05)
    aci2.update(covered=True)
    assert aci2.alpha_t > aci2.alpha  # nudged toward less conservative than the target


def test_aci_alpha_t_stays_bounded():
    aci = AdaptiveConformalInterval(alpha=0.1, gamma=0.5)
    for _ in range(50):
        aci.update(covered=True)
    assert 0 < aci.alpha_t < 1
    for _ in range(50):
        aci.update(covered=False)
    assert 0 < aci.alpha_t < 1


@pytest.fixture(scope="module")
def series():
    df = generate_sales(n_days=400, seed=1)
    return get_single_store(df)["sales"]


def _naive_fn(train, h):
    last = train.iloc[-1]
    return np.full(h, last)


def test_conformal_walk_forward_static_returns_expected_keys(series):
    result = conformal_walk_forward(
        series, _naive_fn, horizon=7, n_folds=6, min_train_size=180, alpha=0.1, adaptive=False
    )
    assert "mean_coverage" in result
    assert "mean_width" in result
    assert result["target_coverage"] == 0.9
    assert result["n_folds"] >= 1
    assert all(f["alpha_t"] == 0.1 for f in result["fold_results"])


def test_conformal_walk_forward_adaptive_tracks_alpha(series):
    result = conformal_walk_forward(
        series, _naive_fn, horizon=7, n_folds=6, min_train_size=180, alpha=0.1, adaptive=True, gamma=0.05
    )
    alphas = [f["alpha_t"] for f in result["fold_results"]]
    assert len(alphas) >= 1
    # adaptive alpha_t should move away from the static starting value at least once
    assert any(a != 0.1 for a in alphas) or len(alphas) == 1


def test_conformal_walk_forward_coverage_reasonable(series):
    result = conformal_walk_forward(
        series, _naive_fn, horizon=7, n_folds=8, min_train_size=180, alpha=0.1, adaptive=False
    )
    assert 0.0 <= result["mean_coverage"] <= 1.0
    assert result["mean_width"] >= 0.0

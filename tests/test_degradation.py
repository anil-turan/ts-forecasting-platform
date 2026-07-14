import numpy as np

from src.monitoring.degradation import baseline_from_errors, cusum, per_step_smape


def test_per_step_smape_zero_for_perfect_forecast():
    y_true = np.array([100.0, 200.0, 300.0])
    y_pred = np.array([100.0, 200.0, 300.0])
    assert np.allclose(per_step_smape(y_true, y_pred), 0.0)


def test_per_step_smape_matches_known_value():
    # SMAPE(100, 150) = |100-150| / ((100+150)/2) * 100 = 40.0
    result = per_step_smape(np.array([100.0]), np.array([150.0]))
    np.testing.assert_allclose(result, [40.0])


def test_baseline_from_errors_returns_mean_and_std():
    errors = np.array([10.0, 12.0, 8.0, 11.0, 9.0])
    mean, std = baseline_from_errors(errors)
    assert mean == np.mean(errors)
    assert std == np.std(errors)


def test_cusum_stays_in_control_for_stable_errors():
    rng = np.random.default_rng(1)
    errors = rng.normal(10.0, 2.0, 60)
    mean, std = 10.0, 2.0
    result = cusum(errors, mean, std, k=0.5, h=5.0)
    assert result["alarm"] is False
    assert result["alarm_index"] is None


def test_cusum_fires_on_sustained_shift():
    rng = np.random.default_rng(1)
    stable = rng.normal(10.0, 2.0, 50)
    shifted = rng.normal(20.0, 2.0, 50)  # sustained 5-sigma-equivalent jump
    errors = np.concatenate([stable, shifted])
    mean, std = 10.0, 2.0
    result = cusum(errors, mean, std, k=0.5, h=5.0)
    assert result["alarm"] is True
    assert result["alarm_index"] >= 50  # alarm shouldn't fire before the shift starts


def test_cusum_does_not_false_alarm_on_single_moderate_transient_spike():
    # A single 5-sigma-equivalent blip (not a sustained shift) shouldn't by
    # itself accumulate past the decision threshold, unlike a genuine
    # sustained shift of the same per-step size (see test above).
    rng = np.random.default_rng(1)
    errors = rng.normal(10.0, 1.0, 60)
    errors[30] = 15.0
    mean, std = 10.0, 1.0
    result = cusum(errors, mean, std, k=0.5, h=5.0)
    assert result["alarm"] is False


def test_cusum_s_neg_detects_sustained_improvement():
    rng = np.random.default_rng(3)
    stable = rng.normal(10.0, 1.0, 40)
    improved = rng.normal(2.0, 1.0, 40)
    errors = np.concatenate([stable, improved])
    result = cusum(errors, 10.0, 1.0, k=0.5, h=5.0)
    assert result["alarm"] is True
    assert result["s_neg"][-1] > result["h"]

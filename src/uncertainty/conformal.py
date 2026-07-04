"""
Conformal prediction intervals for time series forecasts.

Two variants, both distribution-free (no normality assumption, unlike a
parametric +-1.96*sigma interval):

  1. Split conformal (Lei et al., 2018) — a single interval half-width
     calibrated once from historical absolute residuals, then held fixed.
     Gives a finite-sample marginal coverage guarantee under exchangeability.

  2. Adaptive Conformal Inference / ACI (Gibbs & Candes, 2021) — the
     miscoverage target alpha_t is updated online after every observation,
     based on whether the previous interval covered the actual value. The
     interval widens under distribution shift (e.g. a holiday demand spike)
     and narrows back down once residuals shrink again, giving a long-run
     coverage guarantee even when the residual distribution is not static
     -- which split conformal does not guarantee.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def split_conformal_width(calibration_residuals: np.ndarray, alpha: float = 0.1) -> float:
    """Split-conformal interval half-width: the finite-sample-corrected
    (1-alpha) quantile of absolute calibration residuals (Lei et al., 2018).

    Using ceil((n+1)(1-alpha))/n as the quantile level -- rather than plain
    1-alpha -- is what gives the finite-sample marginal coverage guarantee
    P(Y in [pred-w, pred+w]) >= 1-alpha, instead of only an asymptotic one.
    """
    residuals = np.abs(np.asarray(calibration_residuals))
    n = len(residuals)
    if n == 0:
        return 0.0
    q_level = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
    return float(np.quantile(residuals, q_level))


@dataclass
class AdaptiveConformalInterval:
    """Adaptive Conformal Inference (ACI), Gibbs & Candes (2021).

    Maintains a running miscoverage target `alpha_t` (starts at `alpha`).
    After each observation, `alpha_t` is nudged down if the previous
    interval missed -- widening the next interval, since a lower alpha_t
    means a higher quantile level -- and nudged up if it covered,
    narrowing the next interval. This tracks the true local miscoverage
    rate, which is what lets ACI hold long-run coverage near the nominal
    1-alpha under distribution shift, where a fixed split-conformal width
    calibrated on quiet-period residuals would systematically undercover.
    """

    alpha: float = 0.1
    gamma: float = 0.02
    alpha_t: float = field(init=False)

    def __post_init__(self) -> None:
        self.alpha_t = self.alpha

    def width(self, calibration_residuals: np.ndarray) -> float:
        clipped = min(max(self.alpha_t, 1e-6), 1 - 1e-6)
        return split_conformal_width(calibration_residuals, alpha=clipped)

    def update(self, covered: bool) -> None:
        err_t = 0.0 if covered else 1.0
        self.alpha_t = self.alpha_t + self.gamma * (self.alpha - err_t)
        self.alpha_t = min(max(self.alpha_t, 1e-6), 1 - 1e-6)

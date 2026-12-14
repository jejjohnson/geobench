"""The GEV referee: its draws follow the distribution, its tail chances are exact."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

from geobench.worlds.referees import generalised_extreme_value as gev


def test_the_location_moves_with_the_covariate():
    covariate = np.array([0.0, 1.0, 2.0])
    assert gev.moving_location(covariate, 30.0, 1.5, 0.5).tolist() == [
        30.0,
        32.0,
        35.0,
    ]


def test_a_gumbel_exceeds_its_location_with_chance_one_minus_e_inverse():
    # ξ = 0: P(X > μ) = 1 − exp(−1), exactly
    chance = gev.exceedance_probability(30.0, 0.0, 30.0, 1.5, 0.0, 1.5, 0.0)
    assert chance == pytest.approx(1.0 - np.exp(-1.0), rel=1e-12)


def test_the_draws_follow_the_distribution_they_were_drawn_from():
    # 20,000 draws at one covariate; under the right distribution the KS statistic
    # exceeds 1.63 / √n with probability 0.01, so the test's p-value is bounded by it
    rng = np.random.default_rng(0)
    parameters = {"location": 30.0, "slope": 1.5, "curvature": 0.0}
    maxima = gev.draw_maxima(
        np.zeros(20_000), **parameters, scale=1.5, shape=-0.1, rng=rng
    )
    result = stats.kstest(maxima, stats.genextreme(0.1, loc=30.0, scale=1.5).cdf)
    assert result.pvalue > 0.01

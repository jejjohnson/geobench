"""Weighted draws against densities whose answer is known."""

import numpy as np
import pytest

from geobench.tutorials.weighted import weighted_draws


def test_weighted_draws_find_a_skewed_law_from_a_poor_start() -> None:
    """The logarithm of a gamma variable with shape 3, and a normal round it."""

    def log_density(q: np.ndarray) -> np.ndarray:
        return 3 * q[:, 0] - np.exp(q[:, 0]) - 0.5 * (q[:, 1] - q[:, 0]) ** 2

    draws, worth = weighted_draws(
        log_density,
        [1.5, 0.5],
        np.eye(2),
        np.random.default_rng(0),
        proposed=(4000, 20000),
        kept=20000,
    )
    # digamma(3) and trigamma(3); standard errors are below 0.01
    assert worth > 10000
    assert np.allclose(draws.mean(0), 0.92278, atol=0.04)
    assert np.allclose(draws.var(0), [0.39493, 1.39493], atol=0.06)
    assert np.isclose(np.cov(draws.T)[0, 1], 0.39493, atol=0.06)


def test_points_where_the_density_overflows_are_never_drawn() -> None:
    def half(q: np.ndarray) -> np.ndarray:
        return np.where(q[:, 0] > 0, -0.5 * q[:, 0] ** 2, np.nan)

    draws, _ = weighted_draws(half, [0.5], [[1.0]], np.random.default_rng(1))
    assert (draws > 0).all()


def test_too_few_effective_draws_are_an_error() -> None:
    def far(q: np.ndarray) -> np.ndarray:
        return -0.5 * ((q[:, 0] - 40) / 0.01) ** 2

    with pytest.raises(ValueError, match="effective draws"):
        weighted_draws(far, [0.0], [[1.0]], np.random.default_rng(0), proposed=(500,))

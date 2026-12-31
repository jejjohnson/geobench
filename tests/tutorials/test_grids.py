"""The posterior on a grid, against the one that is known on paper."""

from __future__ import annotations

import numpy as np
from scipy.stats import norm

from geobench.tutorials.grids import GridPosterior, weighted_quantiles


def test_the_mean_of_a_normal_has_the_posterior_of_the_textbook() -> None:
    y, spread, reach = np.array([1.0, 2.5, 0.5]), 2.0, 3.0
    grid = GridPosterior(
        {"mean": (-12.0, 12.0, 2401)},
        lambda mean: norm.logpdf(mean, 0.0, reach),
        lambda one, mean: norm.logpdf(one, mean, spread),
    )
    weights = grid.weights(np.sum([grid.each(one) for one in y], axis=0))
    precision = len(y) / spread**2 + 1 / reach**2
    known = norm(y.sum() / spread**2 / precision, precision**-0.5)
    shares = [0.05, 0.5, 0.95]
    found = weighted_quantiles(grid.cells["mean"], weights, shares)
    np.testing.assert_allclose(weights.sum(), 1.0)
    np.testing.assert_allclose(found, known.ppf(shares), atol=1e-3)


def test_a_cell_that_rules_out_a_number_gets_no_weight() -> None:
    grid = GridPosterior(
        {"low": (0.0, 1.0, 2), "high": (2.0, 4.0, 3)},
        lambda low, high: 0 * low,
        lambda y, low, high: np.where((low <= y) & (y <= high), 0.0, -np.inf),
    )
    assert grid.cells["low"].tolist() == [0, 0, 0, 1, 1, 1]
    assert grid.weights(grid.each(0.5)).round(3).tolist() == [0.333] * 3 + [0.0] * 3

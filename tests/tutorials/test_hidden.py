"""Several measurements of one thing: how much more they differ than they say."""

from __future__ import annotations

import numpy as np
from scipy.stats import multivariate_normal, norm

from geobench.tutorials.hidden import hidden_spread


X, S = np.array([0.1, 0.9, 0.4]), np.array([0.2, 0.1, 0.3])


def test_the_chance_is_the_one_of_the_whole_model() -> None:
    tau, c = np.array([0.0, 0.3, 1.0]), 0.5
    # μ integrated out by a very wide normal prior, as one joint normal of x
    joint = [
        multivariate_normal.pdf(X, np.zeros(3), np.diag(S**2 + t**2) + 1e6)
        * norm.pdf(t, 0, c)
        for t in tau
    ]
    fit = hidden_spread(X, S, tau, c)
    np.testing.assert_allclose(fit.chance, joint / np.sum(joint), rtol=1e-4)


def test_without_hidden_spread_it_is_the_weighted_mean() -> None:
    fit = hidden_spread(X, S, [0.0], 1.0)
    np.testing.assert_allclose(fit.mean[0], np.average(X, weights=1 / S**2))
    np.testing.assert_allclose(fit.error[0], (1 / S**2).sum() ** -0.5)


def test_a_large_hidden_spread_makes_all_count_alike() -> None:
    fit = hidden_spread(X, S, [0.0, 1e3], 1e4)
    np.testing.assert_allclose(fit.mean[1], X.mean(), rtol=1e-5)


def test_it_finds_the_spread_of_many_studies() -> None:
    rng = np.random.default_rng(3)
    x = rng.normal(1.0, np.hypot(0.4, 0.2), 4000)
    grid = np.linspace(0, 1, 201)
    fit = hidden_spread(x, np.full(4000, 0.2), grid, 0.5)
    # the error of a spread from 4,000 numbers is about one in ninety
    assert abs(fit.chance @ grid - 0.4) < 0.025

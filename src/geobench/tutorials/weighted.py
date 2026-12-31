"""Draws of a posterior with few numbers, without a chain: proposed around its peak from
a multivariate t distribution, and drawn again by their weights."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np


def weighted_draws(
    log_density: Callable[[np.ndarray], Any],
    peak: Any,
    covariance: Any,
    rng: np.random.Generator,
    *,
    proposed: Sequence[int] = (2000, 3000),
    kept: int = 1000,
    tails: float = 5.0,
    widen: float = 1.1,
    least: float = 300.0,
) -> tuple[np.ndarray, float]:
    """Draws from a density by adaptive importance sampling.

    Each round proposes from a t distribution with `tails` degrees of freedom. The first
    one has the given peak and covariance, and the next ones the mean and covariance of
    the weighted draws before, where no draw counts more than n^(−1/2). The draws that
    are returned come from the last round, by weights that are not cut, so they are
    exact when there are many proposals.

    Args:
        log_density: the log-density, up to a constant, of points of shape (n, D).
        peak: where the density is highest, shape (D,).
        covariance: a guess of the covariance, shape (D, D).
        rng: the random generator.
        proposed: how many points each round proposes.
        kept: how many draws come back.
        tails: degrees of freedom of the t distribution.
        widen: the factor that its scale is stretched with.
        least: the number of effective draws, 1 / Σ w², below which it gives up.

    Returns:
        The draws, shape (kept, D), and how many independent draws they are worth.

    Raises:
        ValueError: if the weighted draws are worth fewer than `least`.

    Examples:
        >>> rng = np.random.default_rng(0)
        >>> normal = lambda q: -0.5 * ((q - 2.0) ** 2).sum(1)
        >>> draws, worth = weighted_draws(normal, [2.0], [[1.0]], rng)
        >>> draws.shape, worth > 1000
        ((1000, 1), True)
    """
    middle, spread = np.asarray(peak, float), np.asarray(covariance, float)
    size = len(middle)
    points, weight = middle[None], np.ones(1)
    for turn, many in enumerate(proposed):
        if turn:
            fair = np.minimum(weight, len(points) ** -0.5)
            middle = np.average(points, axis=0, weights=fair)
            spread = np.atleast_2d(np.cov(points.T, aweights=fair))
        z = rng.standard_normal((many, size))
        z /= np.sqrt(rng.chisquare(tails, many) / tails)[:, None]
        points = middle + widen * z @ np.linalg.cholesky(spread).T
        log_t = -0.5 * (tails + size) * np.log1p((z**2).sum(1) / tails)
        logs = np.asarray(log_density(points)) - log_t
        # points so far out that the density overflows count for nothing
        logs = np.where(np.isfinite(logs), logs, -np.inf)
        weight = np.exp(logs - logs.max())
        weight /= weight.sum()
    worth = float(1 / (weight**2).sum())
    if worth < least:
        raise ValueError(f"only {worth:.0f} effective draws")
    return points[rng.choice(len(points), kept, p=weight)], worth

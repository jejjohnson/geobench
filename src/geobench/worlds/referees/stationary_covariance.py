"""Stationary covariances of one variable with their exact spectra: the truth a set of
features is held against. Lengths are over the length scale and variances are one."""

from __future__ import annotations

import numpy as np
from jaxtyping import Float

from geobench.worlds.referees.random_field import matern32_covariance


def squared_exponential(
    positions: Float[np.ndarray, " element"],
) -> Float[np.ndarray, "element element"]:
    """K_ij = exp(−(x_i − x_j)² / 2)."""
    return np.exp(-(np.subtract.outer(positions, positions) ** 2) / 2.0)


def squared_exponential_spectrum(
    frequencies: Float[np.ndarray, " node"],
) -> Float[np.ndarray, " node"]:
    """p(u) = exp(−u² / 2) / √(2π), with k(h) = ∫ p(u) cos(u h) du."""
    return np.exp(-(frequencies**2) / 2.0) / np.sqrt(2.0 * np.pi)


def matern32(
    positions: Float[np.ndarray, " element"],
) -> Float[np.ndarray, "element element"]:
    """K_ij = (1 + √3 h) exp(−√3 h), h = |x_i − x_j|."""
    points = positions.reshape(-1, 1)
    return matern32_covariance(points, points, 1.0, 1.0)


def matern32_spectrum(
    frequencies: Float[np.ndarray, " node"],
) -> Float[np.ndarray, " node"]:
    """p(u) = 6√3 / (π (3 + u²)²), with k(h) = ∫ p(u) cos(u h) du."""
    return 6.0 * np.sqrt(3.0) / (np.pi * (3.0 + frequencies**2) ** 2)


# The covariance and the spectrum of each name a scenario may use.
COVARIANCES = {
    "squared_exponential": (squared_exponential, squared_exponential_spectrum),
    "matern32": (matern32, matern32_spectrum),
}

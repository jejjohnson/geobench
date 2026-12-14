"""A generalised extreme value distribution whose location moves with a covariate: the
truth of the attribution scenario, whose exceedance probabilities are known exactly."""

from __future__ import annotations

import numpy as np
from jaxtyping import Float
from scipy import stats


def moving_location(
    covariate: Float[np.ndarray, " year"] | float,
    location: float,
    slope: float,
    curvature: float,
) -> Float[np.ndarray, " year"] | float:
    """μ(u) = μ₀ + μ₁ u + μ₂ u².

    Args:
        covariate: u, the covariate of each year   [covariate].
        location: μ₀   [value].
        slope: μ₁   [value per covariate].
        curvature: μ₂   [value per covariate²].

    Examples:
        >>> moving_location(np.array([0.0, 1.0, 2.0]), 30.0, 1.5, 0.5).tolist()
        [30.0, 32.0, 35.0]
    """
    return location + slope * covariate + curvature * covariate**2


def draw_maxima(
    covariate: Float[np.ndarray, " year"],
    location: float,
    slope: float,
    curvature: float,
    scale: float,
    shape: float,
    rng: np.random.Generator,
) -> Float[np.ndarray, " year"]:
    """x_i ~ GEV(μ(u_i), σ, ξ), one maximum a year.

    ξ is the climate convention (ξ < 0 a bounded upper tail); SciPy's ``c`` is −ξ.

    Args:
        covariate: u_i   [covariate].
        location: μ₀   [value].
        slope: μ₁   [value per covariate].
        curvature: μ₂   [value per covariate²].
        scale: σ   [value].
        shape: ξ.
        rng: The generator the scenario's seed made.

    Returns:
        One maximum a year   [value].

    Examples:
        >>> rng = np.random.default_rng(0)
        >>> draw_maxima(np.zeros(4), 30.0, 1.5, 0.0, 1.5, -0.1, rng).shape
        (4,)
    """
    centre = moving_location(covariate, location, slope, curvature)
    return stats.genextreme.rvs(-shape, loc=centre, scale=scale, random_state=rng)


def exceedance_probability(
    level: float,
    covariate: float,
    location: float,
    slope: float,
    curvature: float,
    scale: float,
    shape: float,
) -> float:
    """p(u) = P(X > x | u) for X ~ GEV(μ(u), σ, ξ).

    Args:
        level: x, the level to exceed   [value].
        covariate: u   [covariate].
        location: μ₀   [value].
        slope: μ₁   [value per covariate].
        curvature: μ₂   [value per covariate²].
        scale: σ   [value].
        shape: ξ.

    Examples:
        >>> # ξ = 0 is the Gumbel: P(X > μ) = 1 − e^(−1)
        >>> round(exceedance_probability(30.0, 0.0, 30.0, 1.5, 0.0, 1.5, 0.0), 6)
        0.632121
    """
    centre = moving_location(covariate, location, slope, curvature)
    return float(stats.genextreme.sf(level, -shape, loc=centre, scale=scale))

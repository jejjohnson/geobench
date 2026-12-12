"""The probability ratio of an extreme between two climates, written with SciPy as the
knowledge base's notation states it."""

from __future__ import annotations

import numpy as np
from jaxtyping import Float
from scipy import stats


def gev_probability_ratio(
    parameters: Float[np.ndarray, "draw param"],
    level: float,
    now: float,
    then: float,
) -> Float[np.ndarray, " draw"]:
    """PR = p₁ / p₀, p_k = 1 − G(z; μ₀ + μ₁ u_k, σ, ξ), for each draw of (μ₀, μ₁, σ, ξ).

    SciPy's genextreme takes c = −ξ. A draw for which the level is beyond the upper
    end of the cooler climate's distribution has p₀ = 0 and an infinite ratio.

    Args:
        parameters: Draws of (μ₀, μ₁, σ, ξ).
        level: z, the level reached   [value].
        now: u₁, the covariate of the climate it was reached in.
        then: u₀, the covariate of the climate it is compared with.

    Returns:
        PR for each draw.

    Examples:
        >>> gumbel = np.array([[0.0, 1.0, 1.0, 0.0]])
        >>> ratio = gev_probability_ratio(gumbel, 5.0, 1.0, 0.0)
        >>> bool(np.isclose(ratio[0], (1 - np.exp(-np.exp(-4.0)))
        ...                 / (1 - np.exp(-np.exp(-5.0)))))
        True
    """
    location, slope, scale, shape = parameters.T
    # p_k = 1 − G(z; μ₀ + μ₁ u_k, σ, ξ)
    now_chance = stats.genextreme.sf(
        level, -shape, loc=location + slope * now, scale=scale
    )
    then_chance = stats.genextreme.sf(
        level, -shape, loc=location + slope * then, scale=scale
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(then_chance > 0.0, now_chance / then_chance, np.inf)

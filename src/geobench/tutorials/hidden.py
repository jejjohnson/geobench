"""How far several measurements of one thing lie apart, beyond the errors they state."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from jaxtyping import Float
from numpy.typing import ArrayLike


class Hidden(NamedTuple):
    """What `hidden_spread` finds, for each τ of its grid."""

    chance: Float[np.ndarray, " grid"]
    mean: Float[np.ndarray, " grid"]
    error: Float[np.ndarray, " grid"]


def hidden_spread(
    values: ArrayLike,
    errors: ArrayLike,
    grid: ArrayLike,
    usual: float,
) -> Hidden:
    """p(τ | x), and μ given τ, for x_k ~ N(μ, s_k² + τ²) (random effects).

    μ has a flat prior and is integrated out; τ ≥ 0 has a half-normal prior,
    p(τ) ∝ exp(−τ² / 2c²).

    Args:
        values: x_k, one number of each study   [study].
        errors: s_k, the error that each study states   [study].
        grid: The τ that are tried, evenly spaced   [grid].
        usual: c, how large τ may well be before the data.

    Returns:
        The chance of each τ (they sum to one), and the mean and the error of μ
        under it.

    Examples:
        >>> fit = hidden_spread([0.0, 2.0], [1.0, 1.0], [0.0], 1.0)
        >>> float(fit.mean[0]), round(float(fit.error[0]), 3)
        (1.0, 0.707)
    """
    x, tau = np.asarray(values, float), np.asarray(grid, float)
    wide = tau[:, None] ** 2 + np.asarray(errors, float) ** 2
    weight = (1 / wide).sum(1)
    mean = (x / wide).sum(1) / weight
    score = -0.5 * (np.log(wide) + (x - mean[:, None]) ** 2 / wide).sum(1)
    score -= 0.5 * np.log(weight) + 0.5 * (tau / usual) ** 2
    p = np.exp(score - score.max())
    return Hidden(p / p.sum(), mean, 1 / np.sqrt(weight))

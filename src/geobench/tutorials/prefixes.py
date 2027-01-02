"""Many series that start at the same place and end at different ones, under one
Gaussian law: one Cholesky factor serves them all."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from jaxtyping import Float
from scipy.linalg import solve_triangular


def prefix_surprise(
    covariance: Float[np.ndarray, "step step"],
    series: Sequence[Float[np.ndarray, " _"]],
) -> Float[np.ndarray, " series"]:
    """−log N(yᵢ; 0, Cₙₙ) of every series, where Cₙₙ is the corner of C for its n steps.

    The factor L of C has the factor of each Cₙₙ in its own corner, and
    L⁻¹y up to n needs only y up to n.

    Args:
        covariance: C, at the steps of the longest series or of more.
        series: the values yᵢ, each from the first step on, with no gaps.

    Returns:
        The surprise of each series   [nats].

    Raises:
        numpy.linalg.LinAlgError: C isn't positive definite.

    Examples:
        >>> prefix_surprise(np.eye(2), [np.zeros(1), np.zeros(2)]).round(3).tolist()
        [0.919, 1.838]
    """
    count = np.array([len(y) for y in series])
    steps = count.max()
    factor = np.linalg.cholesky(covariance)[:steps, :steps]
    there = np.arange(steps) < count[:, None]
    y = np.zeros(there.shape)
    y[there] = np.concatenate(series)
    white = solve_triangular(factor, y.T, lower=True).T * there
    # ½ ‖L⁻¹y‖² + Σ log Lₖₖ + ½ n log 2π
    size = (np.log(np.diag(factor)) * there).sum(1)
    return 0.5 * (white**2).sum(1) + size + count / 2 * np.log(2 * np.pi)

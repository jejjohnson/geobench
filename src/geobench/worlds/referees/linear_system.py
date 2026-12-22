"""A linear stochastic system whose modes propagate and decay: the truth of the forecast
scenario, whose best forecast at any lead is known."""

from __future__ import annotations

import numpy as np
from jaxtyping import Float


def rotation_matrix(
    periods: Float[np.ndarray, " pair"], damping: float
) -> Float[np.ndarray, "mode mode"]:
    """A = blockdiag(r R(2π / P_k)): each pair of modes turns once a period and decays.

    Args:
        periods: P_k, the period of each pair   [steps].
        damping: r, the factor each pair keeps per step, below 1.

    Returns:
        A, of two modes per period.

    Examples:
        >>> matrix = rotation_matrix(np.array([4.0]), 1.0)
        >>> bool(np.allclose(matrix, [[0.0, -1.0], [1.0, 0.0]]))
        True
    """
    pairs = periods.size
    matrix = np.zeros((2 * pairs, 2 * pairs))
    for index, period in enumerate(periods):
        angle = 2.0 * np.pi / period
        # r R(θ) = r [[cos θ, −sin θ], [sin θ, cos θ]]
        block = damping * np.array(
            [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
        )
        matrix[2 * index : 2 * index + 2, 2 * index : 2 * index + 2] = block
    return matrix


def run_system(
    matrix: Float[np.ndarray, "mode mode"],
    steps: int,
    rng: np.random.Generator,
    *,
    kick: Float[np.ndarray, "mode mode"] | None = None,
    stationary: Float[np.ndarray, "mode mode"] | None = None,
) -> Float[np.ndarray, "time mode"]:
    """z_{t+1} = A z_t + ξ_t, ξ ~ 𝒩(0, Q), started from its stationary distribution.

    For A = r R, a rotation scaled by r, and Q = I, the stationary covariance is
    I / (1 − r²), so the first state is drawn from it. Any other system is given with
    both of its covariances.

    Args:
        matrix: A.
        steps: How many states.
        rng: The generator of the kicks.
        kick: Q; with None, I.
        stationary: The covariance of the first state; with None, I / (1 − r²).

    Returns:
        The states, one row each.

    Examples:
        >>> rng = np.random.default_rng(0)
        >>> run_system(rotation_matrix(np.array([10.0]), 0.9), 5, rng).shape
        (5, 2)
    """
    modes = matrix.shape[0]
    if kick is not None and stationary is not None:
        states = rng.standard_normal((steps, modes))
        states[0] = np.linalg.cholesky(stationary) @ states[0]
        root = np.linalg.cholesky(kick)
        for step in range(1, steps):
            # z_{t+1} = A z_t + L_Q ξ_t
            states[step] = matrix @ states[step - 1] + root @ states[step]
        return states
    # the stationary spread of A = r R: 1 / √(1 − r²)
    damping = np.sqrt(abs(np.linalg.det(matrix[:2, :2])))
    states = np.zeros((steps, modes))
    states[0] = rng.standard_normal(modes) / np.sqrt(1.0 - damping**2)
    for step in range(1, steps):
        # z_{t+1} = A z_t + ξ_t
        states[step] = matrix @ states[step - 1] + rng.standard_normal(modes)
    return states

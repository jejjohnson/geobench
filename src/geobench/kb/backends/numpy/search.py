"""A bounded search over positive numbers, such as the settings of a covariance."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
from jaxtyping import Float
from scipy import optimize


Search = tuple[float, float, float]
"""Where the search for a number starts, and its lowest and highest value."""


def least_in_logs(
    cost: Callable[[Float[np.ndarray, " setting"]], object],
    searches: Sequence[Search],
    *,
    gradient_too: bool = False,
    flat: float = 1e-2,
) -> Float[np.ndarray, " setting"]:
    """argmin_θ cost(θ), low ≤ θ ≤ high, by L-BFGS-B over log θ.

    Near the least cost the rounding of a likelihood can stop the search before its own
    test is met. Such a stop is accepted where the slope that the limits leave is flat.

    Args:
        cost: Of θ. With ``gradient_too``, the cost and ∂cost/∂log θ.
        searches: The start and the limits of each setting.
        gradient_too: Whether ``cost`` gives its gradient, which is differenced if not.
        flat: The largest slope, per unit of log θ, that counts as flat.

    Raises:
        RuntimeError: If the search stops where the cost still falls.

    Examples:
        >>> found = least_in_logs(lambda x: (np.log(x[0]) - 1) ** 2, [(1, 0.1, 9)])
        >>> found.round(3).tolist()
        [2.718]
    """
    start, low, high = np.log(np.array(searches, dtype=float)).T
    found = optimize.minimize(
        lambda logs: cost(np.exp(logs)),
        start,
        jac=gradient_too or None,
        method="L-BFGS-B",
        bounds=list(zip(low, high, strict=True)),
    )
    slope = np.clip(found.x - found.jac, low, high) - found.x
    if not found.success and np.max(np.abs(slope)) > flat:
        raise RuntimeError(f"the search did not converge: {found.message}")
    return np.exp(found.x)

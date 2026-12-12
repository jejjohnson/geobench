"""The covariance of the random fields the mapping scenarios draw their truth from."""

from __future__ import annotations

import einx
import numpy as np
from jaxtyping import Float


def matern32_covariance(
    first: Float[np.ndarray, "row coord"],
    second: Float[np.ndarray, "col coord"],
    length_scale: float,
    variance: float,
) -> Float[np.ndarray, "row col"]:
    """Matérn-3/2 covariance between two sets of points.

    k(d) = σ² (1 + √3 d / ℓ) exp(−√3 d / ℓ),  d = ‖s − s′‖

    Args:
        first: Positions s   [m].
        second: Positions s′   [m].
        length_scale: ℓ   [m].
        variance: σ²   [value²].

    Returns:
        The covariance matrix   [value²].

    Examples:
        >>> import numpy as np
        >>> points = np.array([[0.0, 0.0], [3.0, 4.0]])
        >>> covariance = matern32_covariance(points, points, 5.0, 2.0)
        >>> covariance.shape
        (2, 2)
        >>> bool(np.allclose(np.diag(covariance), 2.0))
        True
    """
    # s − s′   [m]
    offset = einx.subtract("row coord, col coord -> row col coord", first, second)
    # d = ‖s − s′‖   [m]
    distance = np.sqrt(einx.sum("row col [coord]", offset**2))
    # √3 d / ℓ   [1]
    scaled = np.sqrt(3.0) * distance / length_scale
    # k = σ² (1 + √3 d / ℓ) exp(−√3 d / ℓ)   [value²]
    covariance = variance * (1.0 + scaled) * np.exp(-scaled)
    return covariance

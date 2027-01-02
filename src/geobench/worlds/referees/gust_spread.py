"""How wide a cloud gets in gusts with a strength and a memory: Taylor's law, 1921."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray


def gust_spread(after: ArrayLike, size: ArrayLike, memory: ArrayLike) -> NDArray:
    """The standard deviation of where particles are in Ornstein-Uhlenbeck gusts.

        s(t)² = 2 σ² τ² (t/τ − 1 + e^(−t/τ))

    It is σ t at first and √(2 σ² τ t) in the end. All three may be lengths instead:
    with the distance for the time, `size` is the gust over the wind and `memory` the
    way that the wind goes in a memory.

    Args:
        after: t ≥ 0, the time since the release [s].
        size: σ, the standard deviation of a gust [m/s].
        memory: τ > 0, how long a gust lasts [s].

    Returns:
        s [m], with the three broadcast.
    """
    rounds = np.asarray(after, float) / memory
    # t/τ − 1 + e^(−t/τ), without the loss of digits near zero
    grown = np.where(
        rounds < 1e-3, rounds**2 / 2 - rounds**3 / 6, rounds + np.expm1(-rounds)
    )
    return np.asarray(size) * memory * np.sqrt(2 * grown)

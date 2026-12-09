"""Soundings scattered over the domain, as an imaging sounder leaves them
after clouds.
"""

from __future__ import annotations

import numpy as np
from jaxtyping import Float, Int


def make_soundings(
    overpasses: int,
    points_per_overpass: int,
    domain_size: float,
    rng: np.random.Generator,
) -> tuple[Float[np.ndarray, "obs coord"], Int[np.ndarray, " obs"]]:
    """Soundings scattered over the domain, as an imaging sounder leaves after clouds.

    Each overpass contributes points drawn uniformly over the square domain.

    Args:
        overpasses: Number of overpasses.
        points_per_overpass: Soundings each overpass contributes.
        domain_size: Side of the square domain   [m].
        rng: Random generator.

    Returns:
        The position of every sounding   [m], and the index of its overpass.
    """
    count = overpasses * points_per_overpass
    locations = rng.uniform(0.0, domain_size, (count, 2))
    owners = np.repeat(np.arange(overpasses), points_per_overpass)
    return locations, owners

"""Ground tracks of altimeters, as straight lines across the domain."""

from __future__ import annotations

import einx
import numpy as np
from jaxtyping import Float, Int


def make_tracks(
    satellites: int,
    tracks_per_satellite: int,
    points_per_track: int,
    domain_size: float,
    rng: np.random.Generator,
) -> tuple[Float[np.ndarray, "obs coord"], Int[np.ndarray, " obs"]]:
    """Ground tracks as straight lines that cross the domain from south to north.

    Tracks alternate between leaning east and leaning west, like ascending and
    descending passes, and start at a random position along the southern edge.

    Args:
        satellites: Number of satellites.
        tracks_per_satellite: Tracks each satellite contributes.
        points_per_track: Measurements along each track before clipping.
        domain_size: Side of the square domain   [m].
        rng: Random generator.

    Returns:
        The position of every measurement inside the domain   [m], and the index of
        the satellite that made it.
    """
    locations = []
    owners = []
    northing = np.linspace(0.0, domain_size, points_per_track)
    for satellite in range(satellites):
        for track in range(tracks_per_satellite):
            lean = 0.4 if track % 2 == 0 else -0.4
            start = rng.uniform(-0.2, 1.2) * domain_size
            easting = start + lean * northing
            inside = (easting >= 0.0) & (easting <= domain_size)
            track_locations = einx.id("obs, obs -> obs (1 + 1)", easting, northing)
            locations.append(track_locations[inside])
            owners.append(np.full(int(inside.sum()), satellite))
    return np.concatenate(locations), np.concatenate(owners)

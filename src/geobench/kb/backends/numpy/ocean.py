"""Surface currents from a sea level map, written in NumPy as the knowledge base's
notation states them: geostrophy with the Coriolis parameter of each row, and its
error from the map's.
"""

from __future__ import annotations

import einx
import numpy as np
from jaxtyping import Float


EARTH_ROTATION = 7.2921e-5


def coriolis(latitude: Float[np.ndarray, "y x"]) -> Float[np.ndarray, "y x"]:
    """f = 2Ω sin φ   [s⁻¹].

    Examples:
        >>> float(coriolis(np.array([[0.0]]))[0, 0])
        0.0
    """
    return 2.0 * EARTH_ROTATION * np.sin(np.deg2rad(latitude))


def f_plane_geostrophy(
    height: Float[np.ndarray, "y x"],
    latitude: Float[np.ndarray, "y x"],
    spacing: float,
    gravity: float,
) -> tuple[Float[np.ndarray, "y x"], Float[np.ndarray, "y x"]]:
    """u = −(g/f) ∂η/∂y, v = (g/f) ∂η/∂x, with f = 2Ω sin φ of each cell.

    Args:
        height: η, the sea level map, rows northward   [m].
        latitude: φ of each cell   [°].
        spacing: h, the grid spacing in both directions   [m].
        gravity: g   [m s⁻²].

    Returns:
        u and v   [m s⁻¹].

    Examples:
        >>> rows = np.arange(4.0)[:, None] * np.ones((1, 4))
        >>> u, v = f_plane_geostrophy(rows, np.full((4, 4), 30.0), 1.0, 9.81)
        >>> bool(np.allclose(u, -9.81 / coriolis(np.array([[30.0]]))[0, 0]))
        True
        >>> bool(np.allclose(v, 0.0))
        True
    """
    slope_y, slope_x = np.gradient(height, spacing, spacing)
    parameter = coriolis(latitude)
    # u = −(g/f) ∂η/∂y
    u = -gravity / parameter * slope_y
    # v = (g/f) ∂η/∂x
    v = gravity / parameter * slope_x
    return u, v


def _difference_scale(count: int, spacing: float) -> Float[np.ndarray, " cell"]:
    # the standard deviation of np.gradient's difference of white noise of unit
    # variance: √2 / (2h) inside (centred), √2 / h at the two edges (one-sided)
    scale = np.full(count, np.sqrt(2.0) / (2.0 * spacing))
    scale[[0, -1]] = np.sqrt(2.0) / spacing
    return scale


def f_plane_geostrophy_error(
    latitude: Float[np.ndarray, "y x"],
    spacing: float,
    map_error: float,
    gravity: float,
) -> tuple[Float[np.ndarray, "y x"], Float[np.ndarray, "y x"]]:
    """σ_u = (g/|f|) σ_η √2 / (2h), σ_v likewise: the error of each current from a map
    whose cells err independently by σ_η (√2 / h at an edge, where the difference is
    one-sided).

    Args:
        latitude: φ of each cell   [°].
        spacing: h   [m].
        map_error: σ_η, the error of each cell of the map   [m].
        gravity: g   [m s⁻²].

    Returns:
        σ_u and σ_v   [m s⁻¹].

    Examples:
        >>> sigma_u, _ = f_plane_geostrophy_error(np.full((3, 3), 30.0), 1.0, 1.0, 1.0)
        >>> f = coriolis(np.array([[30.0]]))[0, 0]
        >>> bool(np.isclose(sigma_u[1, 1], np.sqrt(2.0) / 2.0 / f))
        True
    """
    rows, columns = latitude.shape
    scale = gravity / np.abs(coriolis(latitude)) * map_error
    # σ_u from the difference along y, σ_v along x
    sigma_u = einx.multiply("y x, y -> y x", scale, _difference_scale(rows, spacing))
    sigma_v = einx.multiply("y x, x -> y x", scale, _difference_scale(columns, spacing))
    return sigma_u, sigma_v

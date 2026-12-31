"""Places on the globe: as points in space, and on flat maps in km."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np


if TYPE_CHECKING:
    from jaxtyping import Float

    Degrees = Float[np.ndarray, ...]


def on_globe(
    latitude: Degrees, longitude: Degrees, radius: float = 1.0
) -> Float[np.ndarray, "... 3"]:
    """r = R (cos φ cos λ, cos φ sin λ, sin φ).

    Args:
        latitude: φ   [degrees north].
        longitude: λ   [degrees east].
        radius: R; the points have its unit.

    Examples:
        >>> on_globe(np.array([90.0]), np.array([0.0]), 6371.0).round(6).tolist()
        [[0.0, 0.0, 6371.0]]
    """
    lat, lon = np.radians(latitude), np.radians(longitude)
    along = [np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)]
    return radius * np.stack(along, axis=-1)


def equal_area_map(
    latitude: Degrees,
    longitude: Degrees,
    centre: tuple[float, float],
    radius: float = 6371.0,
) -> Float[np.ndarray, "... 2"]:
    """East and north of the centre on Lambert's flat map, which keeps every area.

    With k = R √(2 / (1 + sin φ₀ sin φ + cos φ₀ cos φ cos Δλ)):
    x = k cos φ sin Δλ,  y = k (cos φ₀ sin φ − sin φ₀ cos φ cos Δλ).

    Args:
        latitude: φ   [degrees north].
        longitude: λ   [degrees east].
        centre: φ₀ and λ₀   [degrees].
        radius: R   [km].

    Returns:
        x and y   [km].

    Examples:
        >>> equal_area_map(np.array([33.0]), np.array([0.0]), (32.0, 0.0)).round(1)
        array([[  0. , 111.2]])
    """
    lat = np.radians(latitude)
    east = np.radians(np.asarray(longitude) - centre[1])
    middle = np.radians(centre[0])
    towards = np.cos(middle) * np.cos(lat) * np.cos(east)
    scale = radius * np.sqrt(2 / (1 + np.sin(middle) * np.sin(lat) + towards))
    x = scale * np.cos(lat) * np.sin(east)
    y = scale * (
        np.cos(middle) * np.sin(lat) - np.sin(middle) * np.cos(lat) * np.cos(east)
    )
    return np.stack([x, y], -1)


def local_map(
    latitude: Degrees,
    longitude: Degrees,
    centre: tuple[float, float],
    degree: float = 111.2,
) -> Float[np.ndarray, "... 2"]:
    """East and north of the centre, for a small region where the Earth is flat.

    x = (λ − λ₀) D cos φ₀,  y = (φ − φ₀) D.

    Args:
        latitude: φ   [degrees north].
        longitude: λ   [degrees east].
        centre: φ₀ and λ₀   [degrees].
        degree: D, how long a degree of latitude is   [km].

    Returns:
        x and y   [km].

    Examples:
        >>> local_map(np.array([61.0]), np.array([1.0]), (60.0, 0.0)).round(1)
        array([[ 55.6, 111.2]])
    """
    narrower = np.cos(np.radians(centre[0]))
    x = (np.asarray(longitude) - centre[1]) * degree * narrower
    return np.stack([x, (np.asarray(latitude) - centre[0]) * degree], -1)

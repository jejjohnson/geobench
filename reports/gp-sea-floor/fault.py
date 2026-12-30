"""How the sea floor moves if a rectangle on a buried plane slips: Okada (1985), the vertical motion for pure thrust."""

import jax.numpy as jnp
import numpy as np

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
EARTH = 6371.0  # km
DIP = np.radians(CONFIG["dip"])


def thrust(x, y, depth, dip, length, width):
    """Vertical motion of the surface for a slip of 1 on a rectangle.

    x runs along the strike from the first corner, y across it (up the dip), and `depth` is that of the lower edge. The
    medium has equal elastic constants λ and μ.
    """
    sin, cos = jnp.sin(dip), jnp.cos(dip)
    p, q = y * cos + depth * sin, y * sin - depth * cos

    def corner(xi, eta):
        R = jnp.sqrt(xi**2 + eta**2 + q**2)
        X = jnp.sqrt(xi**2 + q**2)
        low = eta * sin - q * cos
        fifth = (
            jnp.arctan((eta * (X + q * cos) + X * (R + X) * sin) / (xi * (R + X) * cos))
            / cos
        )
        return (
            low * q / (R * (R + xi))
            + sin * jnp.arctan(xi * eta / (q * R))
            - fifth * sin * cos
        )

    return -(
        corner(x, p)
        - corner(x, p - width)
        - corner(x - length, p)
        + corner(x - length, p - width)
    ) / (2 * jnp.pi)


def along_and_across(lat, lon):
    """Kilometres along the trench from the hypocentre to the southwest, and across it from the trench to the land."""
    lat0, lon0 = CONFIG["hypocentre"]
    strike = np.radians(CONFIG["strike"])
    east = EARTH * np.radians(lon - lon0) * np.cos(np.radians((lat + lat0) / 2))
    north = EARTH * np.radians(lat - lat0)
    return east * np.sin(strike) + north * np.cos(strike), CONFIG[
        "offshore"
    ] + east * np.cos(strike) - north * np.sin(strike)


def cut(source):
    """The rectangle without its part above the sea floor, or just below it: middle along, near and far edge down the plane [km], length."""
    middle, across, length, width = source
    down = across / np.cos(DIP)
    return (
        middle,
        jnp.maximum(down - width / 2, CONFIG["buried"]),
        down + width / 2,
        length,
    )


def uplift(source, lat, lon):
    """Motion of the sea floor [m] for a slip of 1 m. The source is (middle along the trench, middle across it, length, width) in km."""
    s, across = along_and_across(lat, lon)
    middle, near, far, length = cut(source)
    # up the dip is towards the trench: y = 0 above the lower edge
    return thrust(
        s - middle + length / 2 + 1e-3,
        far * np.cos(DIP) - across,
        far * np.sin(DIP),
        DIP,
        length,
        far - near,
    )


def magnitude(source, slip):
    """Moment magnitude for a slip in m."""
    _, near, far, length = cut(source)
    return (
        jnp.log10(
            CONFIG["rigidity"] * length * (far - near) * 1e6 * jnp.maximum(slip, 1e-3)
        )
        - 9.1
    ) / 1.5

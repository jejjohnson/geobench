"""A plume of chapter 8 in the wind: plumax's steady Gaussian plume, on cells finer than a pixel."""

import jax
import jax.numpy as jnp
import numpy as np
from plumax.gauss_plume import get_dispersion_params
from plumax.gauss_plume.plume import plume_concentration

from geobench.tutorials.settings import read_settings


jax.config.update("jax_enable_x64", True)
CONFIG = read_settings(__file__)
PIXEL, FINE = CONFIG["pixel"], CONFIG["fine"]
TIMES = round(PIXEL / FINE)  # cells along the side of a pixel


def cells(size=CONFIG["size"]):
    """The middles of the cells along and across the wind, m from the source."""
    along, across = (n * TIMES for n in size)
    x = (np.arange(along) + 0.5) * FINE - CONFIG["upwind"] * PIXEL
    return x, (np.arange(across) - (across - 1) / 2) * FINE


def layers():
    """The middle and the thickness of the layers, m."""
    top, count = CONFIG["top"]
    edges = top * np.linspace(0, 1, count + 1) ** 2
    return (edges[1:] + edges[:-1]) / 2, np.diff(edges)


def column(rate, height=CONFIG["height"], lean=0.0, size=CONFIG["size"]):
    """The gas along a ray that leaves the ground `lean` metres across the wind for each metre up, over the height that it climbs, kg m-2: (across, along)."""
    x, y = cells(size)
    params = get_dispersion_params(CONFIG["stability"])
    total = np.zeros((y.size, x.size))
    for z, dz in zip(*layers(), strict=True):
        total += dz * np.asarray(
            plume_concentration(
                jnp.asarray(x)[None], jnp.asarray(y + lean * z)[:, None], z,
                -CONFIG["spread"], 0.0, height, CONFIG["wind"], 0.0, rate / 3600, params,
            )
        )
    return np.where(x > 0, total, 0.0)  # it starts as wide as the wake of the station


def pixels(values):
    """The mean over the cells of each pixel."""
    a, b = values.shape
    return values.reshape(a // TIMES, TIMES, b // TIMES, TIMES).mean((1, 3))

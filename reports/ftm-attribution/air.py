"""The particle model that every page uses: the wind with height, the turbulence, and
the footprint of one pixel of a satellite, which sees the whole column of air."""

from pathlib import Path

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from plumax.lagrangian import HannaTurbulence, ensemble_footprints
from scipy.ndimage import map_coordinates

from geobench.tutorials.settings import read_settings
from geobench.worlds.referees.eddy_plume import VON_KARMAN


HERE = Path(__file__).resolve().parent
CONFIG = read_settings(__file__)
DEPTH, CELL = CONFIG["depth"], CONFIG["cell"]
AIR_DENSITY = 1.2  # kg m-3, as `compute_footprint` has it
HOUR = 3600.0
SLICES = np.array(CONFIG["slices"], float)
ALONG = (-CELL, CONFIG["reach"] - CELL, round(CONFIG["reach"] / CELL))
ASIDE = (-CONFIG["aside"], CONFIG["aside"], round(2 * CONFIG["aside"] / CELL))


def speed_at(height, at_10m):
    """U(z) = U10 ln(1 + z/z0) / ln(1 + 10/z0) up to the top of the surface layer, and
    the same above."""
    low = jnp.minimum(height, CONFIG["surface_share"] * DEPTH) / CONFIG["roughness"]
    return at_10m * jnp.log1p(low) / jnp.log1p(10 / CONFIG["roughness"])


class WindWithHeight(eqx.Module):
    """The wind of `speed_at`, which blows along (cos a, sin a)."""

    at_10m: float
    angle: float = 0.0

    def __call__(self, time, position):
        speed = speed_at(position[:, 2], self.at_10m)
        return jnp.stack(
            [speed * jnp.cos(self.angle), speed * jnp.sin(self.angle), 0 * speed], -1
        )


def turbulence(speed):
    """The turbulence of a sunny day: Hanna's profiles."""
    friction = VON_KARMAN * speed / np.log1p(10 / CONFIG["roughness"])
    length = -(friction**3) * DEPTH / (VON_KARMAN * CONFIG["lift"] ** 3)
    return HannaTurbulence(
        u_star=friction,
        pbl_height=DEPTH,
        obukhov_length=length,
        w_star=CONFIG["lift"],
    )


def column_footprint(speed, particles=CONFIG["particles"], seed=CONFIG["seed"]):
    """What a leak of 1 kg/s puts above a pixel, by how far upwind and aside the leak is
    [kg m-2 per kg/s] (upwind, aside). The pixel is in the middle of the first cell."""
    middles = (SLICES[1:] + SLICES[:-1]) / 2
    pixel = np.stack([np.full(len(middles), -CELL / 2), 0 * middles, middles], -1)
    # the wind blows towards -x, so that the particles drift to +x, upwind
    (heights,) = ensemble_footprints(
        [WindWithHeight(speed, np.pi)],
        pixel,
        turbulence(speed),
        ALONG,
        ASIDE,
        n_particles=particles,
        t_back=1.3 * CONFIG["reach"] / speed,
        dt=CONFIG["step"],
        pbl_height=DEPTH,
        pbl_fraction=CONFIG["near_ground"] / DEPTH,
        air_density=AIR_DENSITY,
        seed=seed,
    )
    mean = np.diff(SLICES) / DEPTH @ np.asarray(heights)
    mean = mean.reshape(ALONG[2], ASIDE[2])
    # the air above 1 m2 times the share of methane, for 1 kg/s spread over one cell
    return mean * AIR_DENSITY * DEPTH / CELL**2


class Footprints:
    """The footprints of `make_footprints.py`, read between the grid."""

    def __init__(self, file=HERE / "fits/footprints.npz"):
        with np.load(file) as f:
            self.speeds, self.values = f["speeds"], f["values"]

    def __call__(self, upwind, aside, speed):
        """What 1 kg/s puts above a pixel from so far upwind and aside, in metres."""
        level = np.interp(
            np.log(speed), np.log(self.speeds), np.arange(len(self.speeds))
        )
        row = np.asarray(upwind) / CELL
        column = (np.asarray(aside) - ASIDE[0]) / CELL - 0.5
        return map_coordinates(
            self.values,
            [np.full(np.shape(row), level), row, column],
            order=1,
            mode="constant",
            prefilter=False,
        )

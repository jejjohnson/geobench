"""The days of Seville, what can be kept of each year, and the law of the r largest values, fitted on a grid."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import xarray as xr
from pyrox_xtreme.extraction import decluster_separation, r_largest_block_maxima
from pyrox_xtreme.primitives import gev_return_level

from geobench.tutorials.grids import GridPosterior
from geobench.tutorials.settings import read_settings


jax.config.update("jax_enable_x64", True)
HERE = Path(__file__).parent
SEVILLE = HERE.parent / "xev-seville-hottest-day"
CONFIG = read_settings(__file__)
NAMES = ("location", "scale", "shape")


def load():
    """The highest temperature of each day, °C, from NOAA. A day without a reading isn't there."""
    days = pd.read_csv(SEVILLE / "data/noaa.csv", index_col="day", parse_dates=True)
    days = days.highest[days.index.year <= CONFIG["last"]]
    return xr.DataArray(
        days.to_numpy(), coords={"time": days.index.to_numpy()}, dims="time"
    )


def spells(days, apart=CONFIG["apart"]):
    """The hottest day of each hot spell: peaks that are some days apart, the hottest first served."""
    return decluster_separation(days, threshold=-np.inf, min_separation=apart)


def largest(days, r=CONFIG["most"]):
    """The r largest values of each year, the largest first, with their days."""
    return r_largest_block_maxima(days, "YS", r=r, keep_time=True)


@jax.jit
def log_density(top, location, scale, shape):
    """log p(y₁ … yₖ | θ) of one year's largest values, for each k up to their number: (k, cell).

    With t(y) = −log F(y) it is −t(yₖ) + ∑ⱼ [(1 + ξ) log t(yⱼ) − log σ], and for k = 1 the GEV.
    """
    y = jnp.atleast_1d(top)[:, None]
    bent = jnp.abs(shape) > 1e-9
    safe = jnp.where(bent, shape, 1.0)
    z = (y - location) / scale
    inside = 1 + shape * z > 0
    log_t = jnp.where(bent, -jnp.log1p(jnp.where(inside, shape * z, 0.0)) / safe, -z)
    each = jnp.where(inside, (1 + shape) * log_t - jnp.log(scale), -jnp.inf)
    # above the smallest possible value (ξ > 0) t is infinite, and the year is ruled out
    return jnp.cumsum(each, 0) - jnp.where(inside, jnp.exp(log_t), jnp.inf)


def on_grid(axes, prior=CONFIG["prior"]):
    """The posterior of the three parameters on a grid."""

    def log_prior(location, scale, shape):
        return -0.5 * (
            ((location - prior["centre"]) / prior["reach"]) ** 2
            + (scale / prior["spread"]) ** 2
            + (shape / prior["shape"]) ** 2
        )

    return GridPosterior(axes, log_prior, log_density)


def level(period, location, scale, shape):
    """The temperature that a year passes with a chance of 1 / period."""
    return np.asarray(
        gev_return_level(float(period), *map(jnp.asarray, (location, scale, shape)))
    )

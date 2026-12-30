"""What the pages of chapter 4 share: the yearly maxima of Seville, the GEV with its priors on a grid, and what a posterior says."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import xarray as xr
from pyrox_xtreme.extraction import temporal_block_maxima
from pyrox_xtreme.primitives import gev_log_prob, gev_return_level
from scipy.optimize import minimize

from geobench.tutorials.grids import GridPosterior, weighted_quantiles
from geobench.tutorials.settings import read_settings


jax.config.update("jax_enable_x64", True)
HERE = Path(__file__).parent
SEVILLE = HERE.parent / "xev-seville-hottest-day"
CONFIG = read_settings(__file__)
NAMES = ("location", "scale", "shape")
ENDS = (0.5, (1 - CONFIG["inside"]) / 2, (1 + CONFIG["inside"]) / 2)


def seville():
    """The hottest day of each year at Seville airport, °C, and its date."""
    days = pd.read_csv(SEVILLE / "data/noaa.csv", index_col="day", parse_dates=True)
    days = days.highest[days.index.year <= CONFIG["last"]]
    series = xr.DataArray(
        days.to_numpy(), coords={"time": days.index.to_numpy()}, dims="time"
    )
    top = temporal_block_maxima(series, "YS", keep_time=True)
    return pd.Series(top.values, index=pd.to_datetime(top.time_of_max.values))


log_density = jax.jit(gev_log_prob)


def on_grid(axes, prior=CONFIG["prior"]):
    """The posterior of the three parameters on a grid, with the priors of tutorial 1.1."""

    def log_prior(location, scale, shape):
        return -0.5 * (
            ((location - prior["centre"]) / prior["reach"]) ** 2
            + (scale / prior["spread"]) ** 2
            + (shape / prior["shape"]) ** 2
        )

    def of(y, location, scale, shape):
        return log_density(y, location, scale, shape)

    return GridPosterior(axes, log_prior, of)


def level(period, location, scale, shape):
    """What a year passes with a chance of 1 / period."""
    return np.asarray(
        gev_return_level(float(period), *map(jnp.asarray, (location, scale, shape)))
    )


def three(values, weights):
    """Median, and the two ends of the interval. Cells with the same value count as one."""
    apart, where = np.unique(values, return_inverse=True)
    return weighted_quantiles(apart, np.bincount(where, weights), ENDS).tolist()


def ceiling(location, scale, shape):
    """The upper end point μ − σ/ξ, infinite when there is none."""
    ends = shape < 0
    return np.where(ends, location - scale / np.where(ends, shape, -1.0), np.inf)


def best(y, sign=None):
    """The most likely GEV, or the most likely one of a type: `sign` is −1, 0 or 1."""

    def loss(v):
        shape = 0.0 if sign == 0 else sign * np.exp(v[2]) if sign else v[2]
        total = -float(log_density(y, v[0], np.exp(v[1]), shape).sum())
        return total if np.isfinite(total) else 1e10

    start = [y.mean() - 0.5 * y.std(), np.log(0.8 * y.std()), np.log(0.1) if sign else -0.1]
    found = minimize(loss, start, method="Nelder-Mead", options=CONFIG["search"])
    place, width, bend = found.x
    shape = 0.0 if sign == 0 else sign * np.exp(bend) if sign else bend
    fit = (float(place), float(np.exp(width)), float(shape))
    return dict(best=fit, score=-float(found.fun), level=float(level(CONFIG["period"], *fit)))

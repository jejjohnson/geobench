"""The nights and the river of Zaragoza, the smallest value of each block, and the GEV of the numbers with their sign flipped, fitted on a grid."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import xarray as xr
from pyrox_xtreme.extraction import temporal_block_minima
from pyrox_xtreme.primitives import gev_log_prob, gev_return_level

from geobench.tutorials.grids import GridPosterior, weighted_quantiles
from geobench.tutorials.settings import read_settings


jax.config.update("jax_enable_x64", True)
HERE = Path(__file__).parent
CONFIG = read_settings(__file__)
NAMES = ("location", "scale", "shape")
ENDS = (0.5, (1 - CONFIG["inside"]) / 2, (1 + CONFIG["inside"]) / 2)
MONTHS = "JAN FEB MAR APR MAY JUN JUL AUG SEP OCT NOV DEC".split()
LAWS = ("plain", "floored", "log")  # three ways to give the river a law


def nights():
    """The lowest temperature of each day, °C. Some Februaries have only their coldest night."""
    table = pd.read_csv(HERE / "data/nights.csv", index_col="day", parse_dates=True)
    return as_array(table.lowest), table.source


def river(days=CONFIG["days"]):
    """The flow of the Ebro in the years we use, m³/s, as a mean over so many days that ends on the day itself."""
    first, last = map(str, CONFIG["river"])
    return as_array(gauge().flow[first:last].rolling(days).mean().dropna())


def gauge():
    """Every day of the gauge at Zaragoza: the flow, m³/s, and the height on the staff, m."""
    return pd.read_csv(HERE / "data/river.csv", index_col="day", parse_dates=True)


def within(found, span):
    """The minima of the years from the first to the last of a span, both included."""
    return found.sel(time=slice(*map(str, span)))


def as_array(series):
    """A series with its days, for the extraction."""
    return xr.DataArray(
        series.to_numpy(), coords={"time": series.index.to_numpy()}, dims="time"
    )


def smallest(series, start):
    """The smallest value of each year that starts in a given month, with its day."""
    return temporal_block_minima(series, f"YS-{MONTHS[start - 1]}", keep_time=True)


def on_grid(name, *, floor=False, many=None):
    """The posterior of the GEV of −x on a grid, with as many cells along each unknown as the settings say, or `many`. With a floor, laws under which x can fall below zero are ruled out."""
    prior = CONFIG["prior"][name]
    axes = {k: (*ends, many or n) for k, (*ends, n) in CONFIG["grid"][name].items()}

    def log_prior(location, scale, shape):
        total = -0.5 * (
            ((location - prior["centre"]) / prior["reach"]) ** 2
            + (scale / prior["spread"]) ** 2
            + (shape / prior["shape"]) ** 2
        )
        ceiling = ceiling_of(location, scale, shape)
        return np.where(ceiling > 0, -np.inf, total) if floor else total

    return GridPosterior(axes, log_prior, _log_density)


@jax.jit
def _log_density(y, location, scale, shape):
    return gev_log_prob(y, location, scale, shape)


def ceiling_of(location, scale, shape):
    """The largest possible value of the flipped numbers, infinite when there is none."""
    ends = shape < 0
    return np.where(ends, location - scale / np.where(ends, shape, -1.0), np.inf)


def posterior(name, values, *, floor=False):
    """The cells of the grid and the weight of each, given the minima."""
    grid = on_grid(name, floor=floor)
    total = sum(grid.each(-v) for v in values)
    return [grid.cells[k] for k in NAMES], grid.weights(total)


def level(period, cells):
    """What a block falls below with a chance of 1 / period: the return level of −x, flipped back."""
    return -np.asarray(gev_return_level(float(period), *map(jnp.asarray, cells)))


def three(values, weights):
    """Median, and the two ends of the interval."""
    return weighted_quantiles(values, weights, ENDS).tolist()


def river_laws(values):
    """The river's minima under each of the three laws: the cells, the weights and the way back to m³/s."""

    def same(x):
        return x

    return {
        "plain": (*posterior("river", values), same),
        "floored": (*posterior("river", values, floor=True), same),
        "log": (*posterior("log", np.log(values)), np.exp),
    }

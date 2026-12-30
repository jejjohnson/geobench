"""The maps of Iberia, blocks of cells, how many places a block is worth, and the posterior of a GEV on a grid that finds its own ends."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import xarray as xr
from pyrox_xtreme.primitives import gev_log_prob, gev_return_level
from scipy.ndimage import maximum_filter1d

from geobench.tutorials.grids import GridPosterior, weighted_quantiles
from geobench.tutorials.settings import read_settings


jax.config.update("jax_enable_x64", True)
HERE = Path(__file__).parent
SEVILLE = HERE.parent / "xev-seville-hottest-day"
CONFIG = read_settings(__file__)
FIT = read_settings(HERE / "fit.py")
NAMES = ("location", "scale", "shape")
ENDS = (0.5, (1 - CONFIG["inside"]) / 2, (1 + CONFIG["inside"]) / 2)


def load():
    """The highest temperature of each day in each cell, °C: (time, latitude, longitude), and nothing at sea."""
    kept = np.load(HERE / "data/days.npz")
    lat, lon = (
        np.arange(kept[k].min(), kept[k].max() + 0.1, 0.25)
        for k in ("latitude", "longitude")
    )
    maps = np.full((len(kept["time"]), len(lat), len(lon)), np.nan, "f4")
    at = [
        np.round((kept[k] - axis[0]) * 4).astype(int)
        for k, axis in (("latitude", lat), ("longitude", lon))
    ]
    maps[:, *at] = kept["highest"] / 100
    return xr.DataArray(
        maps,
        coords={
            "time": kept["time"].astype("datetime64[ns]"),
            "latitude": lat,
            "longitude": lon,
        },
        dims=("time", "latitude", "longitude"),
    )


def thermometer():
    """The highest temperature of each day at the airport of Seville, °C, from NOAA."""
    file = SEVILLE / "data/noaa.csv"
    return pd.read_csv(file, index_col="day", parse_dates=True).highest


def around(maps, place, side):
    """The cells of a square block with a place in its middle: (time, cell), without the sea."""
    row, column = (
        int(np.abs(maps[k].values - v).argmin())
        for k, v in zip(("latitude", "longitude"), FIT["places"][place], strict=True)
    )
    half = side // 2
    block = maps.values[
        :,
        max(0, row - half) : row + half + 1,
        max(0, column - half) : column + half + 1,
    ].reshape(len(maps), -1)
    return block[:, np.isfinite(block[0])].astype(float)


def rarity(maxima):
    """−log F of each year's maximum among those of its own cell, with a mean of 1: small when the year was extreme there. (year, cell)"""
    ranks = maxima.argsort(0, kind="stable").argsort(0, kind="stable") + 0.5
    e = -np.log(ranks / len(maxima))
    return e / e.mean(0)


def worth(maxima):
    """The extremal coefficient θ: how many independent cells have the same chance as this block that nothing extreme happens. (year, cell)

    If P(no cell passes its own level) = F^θ, then the smallest −log F of the block is exponential with rate θ.
    """
    return float(1 / rarity(maxima).min(1).mean())


@jax.jit
def _total(values, votes, location, scale, shape):
    """∑ₙ vₙ log p(yₙ | θ) in every cell of the grid; a value without a vote is padding."""

    def add(total, one):
        value, vote = one
        each = vote * gev_log_prob(value, location, scale, shape)
        return total + jnp.where(vote > 0, each, 0.0), None

    return jax.lax.scan(add, jnp.zeros_like(location), (values, votes))[0]


def log_prior(location, scale, shape):
    """log p(θ), up to a constant."""
    prior = CONFIG["prior"]
    return -0.5 * (
        ((location - prior["centre"]) / prior["reach"]) ** 2
        + (scale / prior["spread"]) ** 2
        + (shape / prior["shape"]) ** 2
    )


def posterior(values, votes=None, many=CONFIG["cells"]):
    """Location, scale and shape on a grid, and the weight of each cell. A vote says how much a value counts: 1 is one independent year.

    The grid starts wide, and closes in until it ends `reach` posterior spreads from the mean.
    """
    values = np.asarray(values, float)
    votes = np.ones(len(values)) if votes is None else np.asarray(votes, float)
    middle = np.average(values, weights=votes)
    spread = np.sqrt(np.average((values - middle) ** 2, weights=votes))
    low = np.array([middle - 1.5 * spread, 0.4 * spread, -0.8])
    high = np.array([middle + 0.9 * spread, 2.0 * spread, 0.6])
    closed = 0
    while True:
        axes = {k: (*ends, many) for k, *ends in zip(NAMES, low, high, strict=True)}
        grid = GridPosterior(axes, log_prior, gev_log_prob)
        w, cells = (
            grid.weights(_total(values, votes, **grid.cells)),
            np.array([*grid.cells.values()]),
        )
        if closed == 2:
            return cells, w
        mean, step = cells @ w, (high - low) / (many - 1)
        sd = np.sqrt(((cells - mean[:, None]) ** 2) @ w)
        closed += bool(np.all(sd > step))  # until then the peak is between two cells
        sd = np.maximum(sd, step)
        low, high = mean - CONFIG["reach"] * sd, mean + CONFIG["reach"] * sd
        low[1] = max(low[1], 1e-3)


def level(period, cells):
    """The temperature that a year passes with a chance of 1 / period."""
    return np.asarray(gev_return_level(float(period), *map(jnp.asarray, cells)))


def says(values, votes=None, many=CONFIG["cells"]):
    """The level of the long return period and of the typical year, each with the ends of its interval, °C."""
    cells, w = posterior(values, votes, many)
    return {
        name: weighted_quantiles(level(period, cells), w, ENDS).tolist()
        for name, period in (("level", CONFIG["period"]), ("typical", 2))
    }


def votes_of_windows(days, window, room=None):
    """The maxima of all windows of so many days: each different one, and how many windows have it."""
    tops = maximum_filter1d(days, window)[window // 2 : len(days) - (window - 1) // 2]
    return counted(tops, room)


def counted(values, room=None):
    """Each different value and how often it is there, filled up to `room` with values that have no vote, so that a compiled function sees one shape."""
    values, counts = np.unique(values, return_counts=True)
    if room is not None:
        more = room - len(values)
        if more < 0:
            raise ValueError(f"{len(values)} different values do not fit in {room}")
        values, counts = np.pad(values, (0, more), "edge"), np.pad(counts, (0, more))
    return values, counts


def same_law(block, own):
    """The values of a block, each cell moved so that its mean is that of one cell."""
    return block - block.mean(0) + own.mean()

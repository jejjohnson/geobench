"""The rain and the nights of València, the days above a line, and what the events among them say about the one that comes once in 100 years."""

from pathlib import Path

import jax
import numpy as np
import pandas as pd
import xarray as xr
from pyrox_xtreme.extraction import quantile_threshold
from pyrox_xtreme.primitives import gpd_log_prob, gpd_return_level
from scipy.stats import gamma

from geobench.tutorials.grids import GridPosterior, weighted_quantiles
from geobench.tutorials.settings import read_settings


jax.config.update("jax_enable_x64", True)
_log_density = jax.jit(gpd_log_prob)
HERE = Path(__file__).parent
CONFIG = read_settings(__file__)
ENDS = (0.5, (1 - CONFIG["inside"]) / 2, (1 + CONFIG["inside"]) / 2)
FILES = dict(
    rain=HERE.parent / "xev-valencia-wettest-day/data/noaa.csv",
    nights=HERE / "data/nights.csv",
)


def read(name):
    """Every day of a record, mm or °C, NaN where NOAA has none."""
    first, last = CONFIG["years"]
    table = pd.read_csv(FILES[name], index_col="day", parse_dates=True).iloc[:, 0]
    table = table.reindex(pd.date_range(f"{first}-01-01", f"{last}-12-31"))
    return xr.DataArray(
        table.to_numpy(), coords={"time": table.index.to_numpy()}, dims="time"
    )


def line_of(days):
    """The line of the page: the 99th percentile of all days."""
    return quantile_threshold(days, CONFIG["share"])


def posterior(settings):
    """The grid of σ and ξ for the excess of an event over the line."""
    prior = settings["prior"]
    return GridPosterior(
        settings["grid"],
        lambda scale, shape: (
            -0.5 * ((scale / prior["spread"]) ** 2 + (shape / prior["shape"]) ** 2)
        ),
        lambda y, scale, shape: _log_density(y, scale, shape),
    )


def level(excess, u, years, grid):
    """What one event passes once in 100 years: the median and the two ends, with ξ in the middle. Every number in `excess` counts as an event of its own."""
    many = len(excess)
    padded = np.zeros(64 * (many // 64 + 1))  # few sizes to compile for
    padded[:many] = excess
    w = grid.weights(grid.each(padded[:, None])[:many].sum(0))
    keep = w > 1e-9 * w.max()
    scale, shape, w = grid.cells["scale"][keep], grid.cells["shape"][keep], w[keep]
    # how many events a year is unknown too: a Gamma law, in equally likely steps
    k = (np.arange(CONFIG["rates"]) + 0.5) / CONFIG["rates"]
    rates = gamma.ppf(k, len(excess) + 0.5)[:, None] / years
    z = u + np.asarray(gpd_return_level(CONFIG["period"] * rates, scale, shape))
    ws = np.tile(w / w.sum() / len(k), len(k))
    return dict(
        level=weighted_quantiles(z.ravel(), ws, ENDS).tolist(),
        shape=float(weighted_quantiles(shape, w / w.sum(), ENDS)[0]),
        many=len(excess),
    )

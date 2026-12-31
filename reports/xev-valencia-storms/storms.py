"""The rain and the nights of València, the days above a line, and what the events among them say about the one that comes once in 100 years."""

from pathlib import Path

import jax
import numpy as np
import pandas as pd
import xarray as xr
from pyrox_xtreme.extraction import quantile_threshold
from pyrox_xtreme.primitives import gpd_log_prob, gpd_return_level

from geobench.tutorials.peaks import peak_grid, peak_level
from geobench.tutorials.settings import read_settings


jax.config.update("jax_enable_x64", True)
_log_density, _level = jax.jit(gpd_log_prob), jax.jit(gpd_return_level)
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
    return peak_grid(settings["grid"], settings["prior"], _log_density)


def level(excess, u, years, grid):
    """What one event passes once in 100 years: the median and the two ends, with ξ in the middle. Every number in `excess` counts as an event of its own."""
    found = peak_level(
        excess,
        years,
        grid,
        _level,
        period=CONFIG["period"],
        rates=CONFIG["rates"],
        ends=ENDS,
    )
    return found | dict(level=[u + v for v in found["level"]])

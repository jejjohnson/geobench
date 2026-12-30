"""The summers of Iberia, and a line that a share of the days stays below and that moves with something."""

from pathlib import Path

import jax
import numpy as np
import xarray as xr
from pyrox_xtreme.extraction import decluster_runs
from pyrox_xtreme.primitives import gpd_log_prob, gpd_return_level
from scipy.optimize import minimize_scalar

from geobench.tutorials.peaks import peak_grid, peak_level
from geobench.tutorials.settings import read_settings


jax.config.update("jax_enable_x64", True)
_log_density, _level = jax.jit(gpd_log_prob), jax.jit(gpd_return_level)
HERE = Path(__file__).parent
CONFIG = read_settings(__file__)
ENDS = (0.5, (1 - CONFIG["inside"]) / 2, (1 + CONFIG["inside"]) / 2)
MAPS = HERE.parent / "xev-iberia-space-maxima/data/days.npz"


def read():
    """The highest temperature of each day in each cell of Iberia, °C: (time, cell)."""
    kept = np.load(MAPS)
    return xr.DataArray(
        kept["highest"].astype("f4") / 100,
        coords={
            "time": kept["time"].astype("datetime64[ns]"),
            "latitude": ("cell", kept["latitude"]),
            "longitude": ("cell", kept["longitude"]),
        },
        dims=("time", "cell"),
    )


def nearest(maps, place):
    """The number of the cell round a place."""
    away = np.hypot(maps.latitude - place[0], maps.longitude - place[1])
    return int(away.argmin())


def summers(days):
    """Only June, July and August, a row for each year: (year, day) or (year, day, cell)."""
    hot = days.sel(time=days.time.dt.month.isin(CONFIG["months"]))
    years = np.unique(hot.time.dt.year)
    return hot.values.reshape(len(years), -1, *hot.shape[1:]).astype(float)


def warmth(maps):
    """The mean temperature of all cells and all days of a year, over some years in a row, °C."""
    yearly = maps.mean("cell").groupby("time.year").mean()
    return yearly.rolling(
        year=CONFIG["smooth"], center=True, min_periods=CONFIG["enough"]
    ).mean()


def constant(y, share):
    """The value with a share of the numbers below: one of them, as in the library's fit."""
    place = int(np.ceil(share * y.size)) - 1
    return np.partition(y, place)[place]


def moving_line(x, y, share):
    """The start and slope of the line a + b x that a share of y stays below, by the pinball loss. For a given slope the best start is a percentile, so only the slope has to be looked for, and there's one valley."""
    middle = x.mean()
    x = x - middle

    def loss(b):
        r = y - b * x
        r = r - constant(r, share)
        return np.where(r > 0, share * r, (share - 1) * r).mean()

    most = CONFIG["steepest"]
    b = minimize_scalar(
        loss, bounds=(-most, most), options=dict(xatol=CONFIG["close"])
    ).x
    return constant(y - b * x, share) - b * middle, b


def events(excess):
    """The highest excess of each event, by runs; an event never goes from one summer to the next. excess: (year, day)"""
    apart = np.full((len(excess), CONFIG["quiet"]), -1.0)
    flat = xr.DataArray(np.hstack([excess, apart]).ravel(), dims="time")
    peaks = decluster_runs(flat, 0.0, min_separation=CONFIG["quiet"]).values
    return peaks[np.isfinite(peaks)]


def grid_of(settings):
    """The grid of σ and ξ for the excess of an event over the line."""
    return peak_grid(settings["grid"], settings["prior"], _log_density)


def drawn_again(year, rows, share, rng):
    """The start and slope of the line for a record whose summers are drawn again, each in one piece."""
    i = rng.integers(0, len(year), len(year))
    return moving_line(np.repeat(year[i], rows.shape[1]), rows[i].ravel(), share)


def with_line(level, lines):
    """A range of today's level that knows that the line is a guess too: the two halves of both ranges, put together like independent errors. lines: today's line in records drawn again"""
    middle, low, high = level
    a, start, b = np.quantile(lines, (ENDS[1], 0.5, ENDS[2]))
    return [
        middle,
        middle - float(np.hypot(middle - low, start - a)),
        middle + float(np.hypot(high - middle, b - start)),
    ]


def rare(peaks, years, grid):
    """How far over the line one event a century goes: the median and the two ends, and the shape."""
    return peak_level(
        peaks,
        years,
        grid,
        _level,
        period=CONFIG["period"],
        rates=CONFIG["rates"],
        ends=ENDS,
    )

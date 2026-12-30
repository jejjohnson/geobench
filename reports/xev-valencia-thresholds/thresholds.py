"""The rain of València, the lines that a day can be compared with, and what the days above a line say about the storm that comes once in 100 years."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import xarray as xr
from pyrox_xtreme.extraction import (
    quantile_threshold,
    rolling_threshold,
    seasonal_threshold,
    temporal_threshold,
)
from pyrox_xtreme.primitives import gpd_log_prob, gpd_survival
from scipy.stats import gamma

from geobench.tutorials.grids import weighted_quantiles
from geobench.tutorials.settings import read_settings


jax.config.update("jax_enable_x64", True)
HERE = Path(__file__).parent
CONFIG = read_settings(__file__)
ENDS = (0.5, (1 - CONFIG["inside"]) / 2, (1 + CONFIG["inside"]) / 2)
YEAR = 365.25  # days


def rain():
    """The rain of every day, mm, NaN where NOAA has none. The file is that of tutorial 1.2."""
    table = pd.read_csv(
        HERE.parent / "xev-valencia-wettest-day/data/noaa.csv",
        index_col="day",
        parse_dates=True,
    )
    first, last = CONFIG["years"]
    return as_array(
        table.rain.reindex(pd.date_range(f"{first}-01-01", f"{last}-12-31"))
    )


def as_array(series):
    """A series with its days, for the extraction."""
    return xr.DataArray(
        series.to_numpy(), coords={"time": series.index.to_numpy()}, dims="time"
    )


def rolling(days, share, window):
    """A line from the days around each day, which may lack a few of them."""
    enough = int(CONFIG["fewest"] * window)
    return rolling_threshold(days, share, window, min_periods=enough)


def around_the_date(days, share, reach):
    """A line for each date of the year, from the days of every year that are at most `reach` days away from it: a smooth line of the season."""
    near = days.rolling(time=2 * reach + 1, center=True).construct("near")
    line = near.groupby("time.dayofyear").quantile(share, dim=["time", "near"])
    return line.sel(dayofyear=days.time.dt.dayofyear).drop_vars("quantile")


def lines(days, names=("constant", "seasonal", "monthly", "smooth", "rolling")):
    """The lines of the comparison, each with a value for every day, mm."""
    share = CONFIG["share"]
    make = dict(
        constant=lambda: xr.full_like(days, quantile_threshold(days, share)),
        seasonal=lambda: seasonal_threshold(days, share),
        monthly=lambda: temporal_threshold(days, share, "time.month"),
        smooth=lambda: around_the_date(days, share, CONFIG["around"]),
        rolling=lambda: rolling(days, share, CONFIG["window"]),
    )
    return {name: make[name]() for name in names}


def on_grid(grid=CONFIG["grid"]):
    """The cells of the posterior: σ as a share of the mean excess, and ξ."""
    axes = np.meshgrid(*(np.linspace(*grid[k]) for k in ("scale", "shape")))
    return [jnp.asarray(a.ravel()) for a in axes]


@jax.jit
def _log_likelihood(excess, there, scale, shape):
    def one(s, xi):
        return jnp.where(there, gpd_log_prob(excess, s, xi), 0.0).sum()

    return jax.vmap(one)(scale, shape)


@jax.jit
def _expected(levels, line, share, scale, shape):
    """How many days a year pass each level, for one excess day a year."""

    def one(s, xi):
        above = jnp.where(
            levels[:, None] > line, gpd_survival(levels[:, None] - line, s, xi), 1.0
        )
        return above @ share

    return jax.lax.map(lambda c: one(*c), (scale, shape), batch_size=64)


def fitted(days, line, cells):
    """The posterior of one generalised Pareto law for the excess of all days over a line that has a value for each of them: σ, ξ and the weight of every cell, how many days are above, and of how many."""
    there = np.isfinite(line) & np.isfinite(days)
    excess = (days - line)[there & (days > line)]
    padded = np.zeros(256 * (len(excess) // 256 + 1))  # few sizes to compile for
    padded[: len(excess)] = excess
    scale, shape = cells[0] * excess.mean(), cells[1]
    prior = -0.5 * (
        (scale / CONFIG["prior"]["spread"]) ** 2
        + (shape / CONFIG["prior"]["shape"]) ** 2
    )
    total = prior + _log_likelihood(
        jnp.asarray(padded), jnp.arange(len(padded)) < len(excess), scale, shape
    )
    return (
        scale,
        shape,
        np.asarray(jax.nn.softmax(total)),
        len(excess),
        int(there.sum()),
    )


def solve(law, line, year, periods):
    """The rain that comes once in so many years, mm: the median and the two ends for each period. `line` has a value for each day of a year, or of many, and `year` is how many days count in a year."""
    scale, shape, w, many, of = law
    values, days = np.unique(line[np.isfinite(line)], return_counts=True)
    if len(values) > CONFIG["steps"]:  # the means of equal shares of the days
        parts = np.array_split(np.repeat(values, days), CONFIG["steps"])
        values, days = np.array([p.mean() for p in parts]), np.ones(len(parts))
    lowest, highest, n = CONFIG["levels"]
    levels = np.geomspace(lowest, highest, int(n))
    share = jnp.asarray(days / days.sum())
    passed = _expected(jnp.asarray(levels), jnp.asarray(values), share, scale, shape)
    fall = -np.log(np.maximum(np.asarray(passed), 1e-300))
    # how often a day is above the line is unknown too: a Gamma law, in equally likely steps
    k = (np.arange(CONFIG["rates"]) + 0.5) / CONFIG["rates"]
    rates = gamma.ppf(k, many + 0.5) / of * year
    ws, out = np.repeat(w / len(rates), len(rates)), []
    for t in periods:
        found = np.array(
            [np.interp(np.log(rates * t), f, np.log(levels)) for f in fall]
        )
        out.append(weighted_quantiles(np.exp(found).ravel(), ws, ENDS).tolist())
    return out


def level(days, line, cells, periods=(CONFIG["period"],)):
    """The levels of the year for each period, the medians and ends of σ and ξ, and how many days are above the line."""
    law = fitted(days, line, cells)
    told = [weighted_quantiles(np.asarray(c), law[2], ENDS).tolist() for c in law[:2]]
    return solve(law, line, YEAR, periods), told, law[3]


def month_levels(days, line, month, cells, period):
    """What each month passes once in so many years, when one law holds for the excess of all months."""
    law = fitted(days, line, cells)
    long = [31, 28.25, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
    return [solve(law, line[month == m + 1], long[m], [period])[0] for m in range(12)]

"""What the pages of chapter 5 share: the storms of València above a line, and the posterior of a generalised Pareto law for their excess."""

from pathlib import Path

import jax
import numpy as np
import pandas as pd
import xarray as xr
from pyrox_xtreme.extraction import decluster_runs, quantile_threshold
from pyrox_xtreme.primitives import gpd_log_prob
from scipy.optimize import minimize

from geobench.tutorials.events import peak_days
from geobench.tutorials.grids import weighted_quantiles
from geobench.tutorials.peaks import peak_grid
from geobench.tutorials.settings import read_settings


jax.config.update("jax_enable_x64", True)
log_density = jax.jit(gpd_log_prob)
HERE = Path(__file__).parent
CONFIG = read_settings(__file__)
ENDS = (0.5, (1 - CONFIG["inside"]) / 2, (1 + CONFIG["inside"]) / 2)
YEARS = CONFIG["years"][1] - CONFIG["years"][0] + 1


def rain():
    """The rain of every day, mm, NaN where NOAA has none. The file is that of tutorial 1.2."""
    file = HERE.parent / "xev-valencia-wettest-day/data/noaa.csv"
    table = pd.read_csv(file, index_col="day", parse_dates=True).rain
    first, last = CONFIG["years"]
    table = table.reindex(pd.date_range(f"{first}-01-01", f"{last}-12-31"))
    return xr.DataArray(
        table.to_numpy(), coords={"time": table.index.to_numpy()}, dims="time"
    )


def line_of(days):
    """The line of chapter 3: the 99th percentile of all days."""
    return quantile_threshold(days, CONFIG["share"])


def storms(days, u):
    """The wettest day of each storm above a line, mm, by runs, and its place in the record. A missing day counts as a dry one."""
    dry = days.fillna(0.0)
    kept = decluster_runs(dry, u, min_separation=CONFIG["quiet"])
    place = peak_days(dry.values, u, np.flatnonzero(kept.notnull()))
    return dry.values[place], place


def posterior(settings=CONFIG):
    """The grid of σ and ξ, with the priors of tutorial 1.2."""
    return peak_grid(settings["grid"], settings["prior"], log_density)


def padded(excess, steps=256):
    """The excesses in one of a few sizes, so that a new record compiles nothing, and which of them are real."""
    out = np.zeros(steps * (len(excess) // steps + 1))
    out[: len(excess)] = excess
    return out, np.arange(len(out)) < len(excess)


def weigh(grid, excess):
    """The posterior weight of every cell, given the excesses."""
    e, there = padded(np.asarray(excess))
    return grid.weights((grid.each(e[:, None]) * there[:, None]).sum(0))


def three(values, weights):
    """Median, and the two ends of the interval. Cells with the same value count as one."""
    apart, where = np.unique(values, return_inverse=True)
    return weighted_quantiles(apart, np.bincount(where, weights), ENDS).tolist()


def best(excess, weights=None):
    """The most likely law: σ, ξ and its log-likelihood. With `weights`, each excess counts that much."""
    excess = np.asarray(excess, float)
    weights = np.ones(len(excess)) if weights is None else weights
    mean = float(weights @ excess / weights.sum())

    def loss(v):
        total = -float(
            weights @ np.asarray(log_density(excess / mean, np.exp(v[0]), v[1]))
        )
        return total if np.isfinite(total) else 1e10

    found = minimize(loss, [0.0, 0.05], method="Nelder-Mead", options=CONFIG["search"])
    score = -float(found.fun) - np.log(mean) * weights.sum()
    return [float(np.exp(found.x[0]) * mean), float(found.x[1]), float(score)]


def held(ranges, truth):
    """How often the ranges of made-up records hold the truth, lie below or above it, and how wide they are."""
    t = np.asarray(ranges)
    return dict(
        holds=float(((t[:, 1] <= truth) & (truth <= t[:, 2])).mean()),
        low=float((t[:, 2] < truth).mean()),
        high=float((t[:, 1] > truth).mean()),
        wide=float(np.median(t[:, 2] - t[:, 1])),
    )

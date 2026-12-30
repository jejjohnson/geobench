"""Storms made from the seasonal rate of València, in two ways: by inversion and by thinning."""

import json
import sys
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from pyrox_xtreme.point_processes.primitives import (
    ipp_sample_inversion,
    ipp_sample_thinning,
)

from geobench.tutorials.settings import read_settings


HERE = Path(__file__).parent
CONFIG = read_settings(__file__)
SEASON = HERE.parent / "xev-valencia-rain-season"
sys.path.insert(1, str(SEASON))
from season import (
    CONFIG as RATE,
    ENDS,
    STARTS,
    YEARS,
    by_month,
    storms,
    waves,
)


jax.config.update("jax_enable_x64", True)
__all__ = ["ENDS", "STARTS", "YEARS"]  # passed on
EDGES = np.linspace(0, 1, CONFIG["grid"] + 1)


def fitted():
    """The coefficients of the seasonal rate: the most likely ones."""
    return jnp.array(json.loads((SEASON / "fits/fit.json").read_text())["beta"])


def drawn():
    """Draws of the coefficients from their posterior."""
    return jnp.array(np.load(SEASON / "fits/draws.npz")["all"])


def log_rate(beta):
    """The logarithm of the rate, storms a year, at times in years."""
    return lambda t: waves(t, RATE["waves"]) @ beta


def clock(beta, points=CONFIG["grid"]):
    """The storms expected from the start of the year until each edge of a grid, with the rate at the middle of each step."""
    edges = jnp.linspace(0, 1, points + 1)
    steps = jnp.exp(log_rate(beta)((edges[1:] + edges[:-1]) / 2)) / points
    return edges, jnp.append(0.0, jnp.cumsum(steps))


@partial(jax.jit, static_argnames="points")
def by_inversion(key, beta, points=CONFIG["grid"]):
    """A year of storms: points thrown on the clock, and read back on the calendar."""
    edges, ahead = clock(beta, points)
    times, mask, _ = ipp_sample_inversion(
        key, lambda y: jnp.interp(y, ahead, edges), ahead[-1], CONFIG["room"]
    )
    return times, mask


def highest(beta):
    """The highest rate on the grid."""
    return jnp.exp(log_rate(beta)(jnp.asarray(EDGES))).max()


@jax.jit
def by_thinning(key, beta, top):
    """A year of storms: candidates at a constant rate `top`, each kept with a chance of rate over top. And how many candidates there were."""
    return ipp_sample_thinning(key, log_rate(beta), 1.0, top, CONFIG["candidates"])


def many(sampler, years, seed, *args):
    """`years` independent years, one row each: the times, and which of them count."""
    keys = jax.random.split(jax.random.PRNGKey(seed), years)
    out = jax.lax.map(lambda k: sampler(k, *args), keys, batch_size=CONFIG["batch"])
    return tuple(np.asarray(part) for part in out)


def monthly(times, mask):
    """Storms a year in each month."""
    return by_month(times[mask]) / len(times)


def real():
    """The record as the samplers give theirs: one row a year."""
    table = storms()
    times = np.ones((YEARS, CONFIG["room"]))
    mask = np.zeros(times.shape, bool)
    for year, phase in table.groupby("year").phase:
        row = year - RATE["years"][0]
        times[row, : len(phase)], mask[row, : len(phase)] = phase, True
    return times, mask

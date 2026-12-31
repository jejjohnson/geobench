"""A GEV whose location, log scale and shape can each have a line in time, in every cell of Iberia. Pages 8.4 and 8.5 use it."""

from typing import NamedTuple

import jax.numpy as jnp
import numpy as np
from moving import HERE, Law
from pyrox_xtreme.primitives import gev_return_level
from trends import NOTHING, decades

from geobench.tutorials.settings import read_settings


MAXIMA = HERE.parent / "xev-iberia-space-maxima/fits/maxima.npz"
CONFIG = read_settings(__file__)
PRIOR = CONFIG["prior"]
FIRST = 1950
# which of the three have a trend
MODELS = dict(
    still=(), place=("place",), width=("place", "width"), all=("place", "width", "bend")
)


class Cells(NamedTuple):
    years: np.ndarray  # (year,)
    maxima: np.ndarray  # (cell, year), °C
    latitude: np.ndarray  # (cell,)
    longitude: np.ndarray  # (cell,)


def cells():
    """The hottest day of each year in every cell of Iberia."""
    kept = np.load(MAXIMA)
    top = kept["maxima"].T.astype(float)
    return Cells(
        FIRST + np.arange(top.shape[1], dtype=float),
        top,
        kept["latitude"],
        kept["longitude"],
    )


def cell_of(where, place):
    """The cell that is nearest to a latitude and a longitude."""
    return int(np.hypot(where.latitude - place[0], where.longitude - place[1]).argmin())


def three_lines(years, middle, moves):
    """μ, log σ and ξ on a line each: the coefficients are the value in the middle and the trend per decade of each one in turn. What isn't in `moves` stands still."""
    x = decades(years, middle)
    pair, none = np.c_[np.ones_like(x), x], np.zeros((len(x), 2))
    reach = [CONFIG["trends"][k] if k in moves else NOTHING for k in CONFIG["trends"]]
    spread = [PRIOR["reach"], reach[0], 1e4, reach[1], PRIOR["shape"], reach[2]]
    return Law(
        jnp.asarray(np.c_[pair, none, none]),
        jnp.asarray(np.c_[none, pair, none]),
        jnp.asarray(np.c_[none, none, pair]),
        jnp.asarray([PRIOR["centre"], 0.0, 0.0, 0.0, 0.0, 0.0]),
        jnp.asarray(np.diag(np.array(spread) ** -2.0)[None]),
        jnp.zeros(1),
        2,
        PRIOR["spread"],
    )


def numbers(draws, x):
    """Location, scale and shape of a year that is x decades from the middle."""
    return (
        draws[:, 0] + draws[:, 1] * x,
        jnp.exp(draws[:, 2] + draws[:, 3] * x),
        draws[:, 4] + draws[:, 5] * x,
    )


def level(period, draws, x):
    """What a year passes with a chance of 1 / period, in the climate of the year x."""
    return gev_return_level(float(period), *numbers(draws, x))

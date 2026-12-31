"""Straight lines in time for the location of a GEV, and what a posterior says about them. Pages 8.1 to 8.3 use them."""

import jax.numpy as jnp
import numpy as np
import pandas as pd
from laws import CONFIG as LAWS, SEVILLE, seville
from moving import Law
from pyrox_xtreme.primitives import gev_return_level, gev_survival


PRIOR = LAWS["prior"]
NOTHING = 1e-6  # °C per decade: a slope this small is none


def record():
    """The years of Seville's record, and the hottest day of each, °C."""
    top = seville()
    return top.index.year.to_numpy().astype(float), top.to_numpy()


def later_years(until):
    """The hottest day of the years after the record, that no fit of the record sees."""
    days = pd.read_csv(SEVILLE / "data/noaa.csv", index_col="day", parse_dates=True)
    top = days.highest.groupby(days.index.year).max()
    top = top[(top.index > LAWS["last"]) & (top.index <= until)]
    return top.index.to_numpy().astype(float), top.to_numpy()


def decades(years, origin):
    """How many decades after the origin."""
    return (np.asarray(years, float) - origin) / 10


def straight(years, origin, slope_sd, centre=PRIOR["centre"]):
    """μₜ = μ₀ + β (t − origin) / 10, one σ and one ξ. The coefficients are μ₀, β, log σ, ξ, with the priors of tutorial 1.1. The law stands still for a slope_sd of 0."""
    x = decades(years, origin)
    n, o = np.ones_like(x), np.zeros_like(x)
    tight = [
        PRIOR["reach"] ** -2,
        (slope_sd or NOTHING) ** -2,
        1e-8,  # the prior of the scale is not a normal one
        PRIOR["shape"] ** -2,
    ]
    return Law(
        jnp.asarray(np.c_[n, x, o, o]),
        jnp.asarray(np.c_[o, o, n, o]),
        jnp.asarray(np.c_[o, o, o, n]),
        jnp.array([centre, 0.0, 0.0, 0.0]),
        jnp.asarray(np.diag(tight)[None]),
        jnp.zeros(1),
        2,
        PRIOR["spread"],
    )


def numbers(draws, x):
    """Location, scale and shape of a year that is x decades from the origin."""
    return draws[:, 0] + draws[:, 1] * x, jnp.exp(draws[:, 2]), draws[:, 3]


def level(period, draws, x):
    """What a year passes with a chance of 1 / period, in the climate of the year x."""
    return gev_return_level(float(period), *numbers(draws, x))


def chance(height, draws, x):
    """The chance that the year x passes a height."""
    return gev_survival(height, *numbers(draws, x))

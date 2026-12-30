"""The storms of València, and three rates for them: constant, one a month, and a sum of waves that go around the year."""

from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from pyrox_xtreme.point_processes.primitives import ipp_log_prob
from scipy import stats

from geobench.tutorials.settings import read_settings


jax.config.update("jax_enable_x64", True)
HERE = Path(__file__).parent
CONFIG = read_settings(__file__)
RAIN = HERE.parent / "xev-valencia-wettest-day/data/noaa.csv"
ENDS = (0.5, (1 - CONFIG["inside"]) / 2, (1 + CONFIG["inside"]) / 2)
YEARS = CONFIG["years"][1] - CONFIG["years"][0] + 1
LENGTHS = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]) / 365
STARTS = np.concatenate([[0.0], np.cumsum(LENGTHS)])
GRID = (np.arange(CONFIG["grid"]) + 0.5) / CONFIG["grid"]


def heavy_days():
    """The days with a lot of rain, in mm."""
    rain = pd.read_csv(RAIN, parse_dates=["day"]).set_index("day").rain
    rain = rain.loc[str(CONFIG["years"][0]) : str(CONFIG["years"][1])]
    return rain[rain >= CONFIG["heavy"]]


def storms():
    """The first day of each storm: heavy days that follow each other are one. With its year, the time of year from 0 to 1, and the rain of its wettest day."""
    heavy = heavy_days()
    apart = heavy.index.to_series().diff().dt.days
    which = (~(apart <= CONFIG["apart"])).cumsum().to_numpy()
    first = heavy.index.to_series().groupby(which).first()
    # a month has the same place in every year, also when February has 29 days
    month = first.dt.month.to_numpy() - 1
    within = (first.dt.day - 0.5) / first.dt.days_in_month
    return pd.DataFrame(
        dict(
            day=first.to_numpy(),
            year=first.dt.year.to_numpy(),
            phase=STARTS[month] + within.to_numpy() * LENGTHS[month],
            rain=heavy.groupby(which).max().to_numpy(),
        )
    )


def phase_of(date):
    """Where a date such as 10-01 is in the year, from 0 to 1."""
    return (pd.Timestamp(f"2001-{date}").dayofyear - 1) / 365


def waves(t, many):
    """1, cos 2πt, sin 2πt, cos 4πt, … for times t in years: one column each."""
    turns = 2 * jnp.pi * jnp.arange(1, many + 1) * jnp.asarray(t)[..., None]
    pairs = jnp.stack([jnp.cos(turns), jnp.sin(turns)], -1)
    ones = jnp.ones((*pairs.shape[:-2], 1))
    return jnp.concatenate([ones, pairs.reshape(*pairs.shape[:-2], 2 * many)], -1)


def log_prior(beta):
    p = CONFIG["prior"]
    return -0.5 * (
        ((beta[0] - p["level"]) / p["reach"]) ** 2 + ((beta[1:] / p["wave"]) ** 2).sum()
    )


def log_joint(beta, phase, mask, years):
    """The log-likelihood of the storms, Σ log λ(t) − ∫ λ, plus the log-prior of the coefficients."""
    many = (len(beta) - 1) // 2
    whole = years * jnp.exp(waves(GRID, many) @ beta).mean()
    like = ipp_log_prob(phase, mask, lambda t: waves(t, many) @ beta, whole)
    return like + log_prior(beta)


@partial(jax.jit, static_argnames="many")
def fit_waves(phase, mask, years, many):
    """The most likely coefficients, by Newton's method, and the covariance of a normal law around them. `mask` says which of the storms count."""

    def loss(b):
        return -log_joint(b, phase, mask, years)

    def newton(beta, _):
        step = jnp.linalg.solve(jax.hessian(loss)(beta), jax.grad(loss)(beta))
        # no step is longer than one unit of the logarithm
        return beta - step / jnp.maximum(1.0, jnp.abs(step).max()), None

    start = jnp.zeros(2 * many + 1).at[0].set(jnp.log((mask.sum() + 0.5) / years))
    beta, _ = jax.lax.scan(newton, start, None, length=CONFIG["steps"])
    return beta, jnp.linalg.inv(jax.hessian(loss)(beta))


def share_of_months(start, days):
    """How much of a window lies in each month, in years. The window may go past the end of the year."""
    ends = start + days / 365
    out = np.zeros(12)
    for shift in (0, 1):
        a, b = (
            np.maximum(STARTS[:-1] + shift, start),
            np.minimum(STARTS[1:] + shift, ends),
        )
        out += np.maximum(b - a, 0)
    return out


def in_window(start, days):
    """The times of year at the middle of each day of a window."""
    return (start + (np.arange(days) + 0.5) / 365) % 1


def by_month(phase):
    return np.histogram(phase, STARTS)[0]


def month_law(n, years):
    """The gamma posterior of the rate of each month, storms a year."""
    p = CONFIG["prior"]["months"]
    return stats.gamma(n + p["shape"], scale=1 / (LENGTHS * years + p["years"] / 12))


def ahead_of(beta):
    """The storms expected from the start of the year until each edge of the grid."""
    rate = np.exp(waves(GRID, (len(beta) - 1) // 2) @ beta)
    return np.concatenate([[0], np.cumsum(rate) / len(rate)])

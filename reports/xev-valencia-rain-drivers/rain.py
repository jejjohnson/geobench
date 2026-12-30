"""The wet days of València, the lows round it, and a daily Hawkes process whose background moves with the season and with the lows.

On day d the rate is λ_d = exp(x_d · β) + n Σ_k (1 − r) r^(k−1) y_(d−k), where y is 1 on a wet day, and the chance of a wet day is 1 − exp(−λ_d). So a wet day has n children on average, and the mean delay of a child is 1 / (1 − r) days.
"""

from functools import partial
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from jax.nn import log_sigmoid, sigmoid
from scipy.optimize import minimize

from geobench.tutorials.globe import on_globe
from geobench.tutorials.kernels import yearly_waves
from geobench.tutorials.settings import read_settings


jax.config.update("jax_enable_x64", True)
HERE = Path(__file__).parent
CONFIG = read_settings(__file__)
RAIN = HERE.parent / "xev-valencia-wettest-day/data/noaa.csv"
EARTH = 6371.0  # km
ENDS = (0.5, (1 - CONFIG["inside"]) / 2, (1 + CONFIG["inside"]) / 2)
BACKGROUNDS = ("constant", "season", "low")


def triple(values):
    """The median and the 90 % range."""
    return np.quantile(values, ENDS).tolist()


def daily_rain():
    """The rain of every day in mm, with a gap where it's missing."""
    first, last = CONFIG["years"]
    rain = pd.read_csv(RAIN, parse_dates=["day"]).set_index("day").rain
    return rain.asfreq("D").loc[str(first) : str(last)]


def lows():
    """The centres of the lows, every six hours, with the day."""
    rows = pd.read_csv(HERE / "data/lows.csv", parse_dates=["time"])
    return rows.assign(day=rows.time.dt.floor("D"))


def closeness(rows, days, lat, lon, width):
    """exp(−½ (distance / width)²) of the low that comes nearest to a place on each day, and 0 without one."""
    apart = on_globe(rows.lat, rows.lon, EARTH) - on_globe(lat, lon, EARTH)
    near = np.exp(-0.5 * (np.linalg.norm(apart, axis=-1) / width) ** 2)
    nearest = pd.Series(near, rows.index).groupby(rows.day).max()
    return nearest.reindex(days).fillna(0.0).to_numpy()


def season(days):
    """cos and sin of the time of year, a pair of columns for each wave."""
    year = (days.dayofyear.to_numpy() - 0.5) / 365.25
    return yearly_waves(year, CONFIG["waves"])[:, 1:]


def design(background, days, near=None):
    """The columns of a background. The first one is 1."""
    columns = [np.ones((len(days), 1))]
    if background != "constant":
        columns.append(season(days))
    if background == "low":
        columns.append(near[:, None])
    return np.concatenate(columns, 1)


def widths(background):
    """The width of the prior of each coefficient."""
    prior = CONFIG["prior"]
    waves = 0 if background == "constant" else 2 * CONFIG["waves"]
    return np.array(
        [
            prior["level"][1],
            *[prior["wave"]] * waves,
            *[prior["low"]] * (background == "low"),
        ]
    )


def left_over(wet, stay):
    """Σ_k r^(k−1) y_(d−k) on each day: what is left of the lifts of the wet days before."""

    def day(left, y):
        return stay * left + y, left

    return jax.lax.scan(day, 0.0, wet)[1]


def log_chances(rate, wet):
    """The log of the chance of what came on each day."""
    return jnp.where(wet > 0, jnp.log(-jnp.expm1(-rate)), -rate)


def parts(q, x, wet, children, stay):
    """The background of each day and the lift by the wet days before it. `stay` is None, or a fixed r."""
    many = x.shape[1]
    ground = jnp.exp(x @ q[:many])
    if not children:
        return ground, jnp.zeros_like(ground)
    r = sigmoid(q[many + 1]) if stay is None else stay
    return ground, sigmoid(q[many]) * (1 - r) * left_over(wet, r)


@partial(jax.jit, static_argnames="children")
@jax.value_and_grad
def loss(q, x, width, wet, counts, stay, children):
    """−log posterior: normal priors on the coefficients, flat ones between 0 and 1 on n and r."""
    many = x.shape[1]
    middle = jnp.zeros(many).at[0].set(np.log(CONFIG["prior"]["level"][0]))
    log_prior = -0.5 * (((q[:many] - middle) / width) ** 2).sum()
    log_prior += (log_sigmoid(q[many:]) + log_sigmoid(-q[many:])).sum()
    chances = log_chances(sum(parts(q, x, wet, children, stay)), wet)
    return -log_prior - jnp.where(counts, chances, 0.0).sum()


@partial(jax.jit, static_argnames="children")
def bend(q, x, width, wet, counts, stay, children):
    return jax.hessian(lambda q: loss(q, x, width, wet, counts, stay, children)[0])(q)


class Fit(NamedTuple):
    """The peak of the posterior and its covariance, for the coefficients and the logits of n and r."""

    peak: np.ndarray
    spread: np.ndarray
    children: bool
    stay: float | None

    def draws(self, many, rng):
        """The coefficients, and n and r, from a normal law around the peak."""
        q = rng.multivariate_normal(self.peak, self.spread, many)
        k = q.shape[1] - self.logits
        return q[:, :k], 1 / (1 + np.exp(-q[:, k:]))

    @property
    def logits(self):
        return 0 if not self.children else 1 if self.stay is not None else 2

    @property
    def numbers(self):
        """n and r at the peak."""
        n, r = [*(1 / (1 + np.exp(-self.peak[len(self.peak) - self.logits :]))), 0, 0][
            :2
        ]
        return float(n), float(r if self.stay is None else self.stay)


def fit(background, x, wet, counts, children=True, stay=None):
    """The background's coefficients, with children or without. `counts` says which days count."""
    start = np.zeros(x.shape[1])
    start[0] = np.log(CONFIG["prior"]["level"][0])
    if children:
        n, r = CONFIG["start"]
        logits = [np.log(v / (1 - v)) for v in (n, r)]
        start = np.append(start, logits if stay is None else logits[:1])
    data = jnp.asarray(x), widths(background), jnp.asarray(wet, float), counts, stay
    found = minimize(
        lambda q: [np.asarray(v) for v in loss(q, *data, children)], start, jac=True
    )
    spread = np.linalg.inv(np.asarray(bend(found.x, *data, children)))
    return Fit(found.x, spread, children, stay)


def split(found, x, wet):
    """The background and the lift of each day, at the peak."""
    both = parts(found.peak, x, jnp.asarray(wet, float), found.children, found.stay)
    return [np.asarray(v) for v in both]


def score(found, x, wet, counts):
    """The log-probability of the days that count."""
    chances = log_chances(sum(split(found, x, wet)), jnp.asarray(wet, float))
    return float(np.asarray(chances)[counts].sum())


def make(found, x, copies, rng):
    """Made records: for each day (row) and copy, whether it's wet."""
    many = x.shape[1]
    ground, (n, r) = np.exp(x @ found.peak[:many]), found.numbers
    out, left = np.zeros((len(x), copies), bool), np.zeros(copies)
    for d, base in enumerate(ground):
        rate = base + n * (1 - r) * left
        out[d] = rng.random(copies) < -np.expm1(-rate)
        left = r * left + out[d]
    return out

"""What the pages of chapter 12 share: the wettest day of the year at many stations, a GEV at each of them, and a group that the stations belong to.

A station has three numbers, v = (log μ, log(σ/μ), ξ). Alone, it has a wide Gaussian prior. In a group, the prior is N(centre, spread²), and centre and spread are unknown too (`group.py` and `laplace.py`).
"""

from functools import partial
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from pyrox_xtreme.primitives import (
    gev_icdf,
    gev_log_prob,
    gev_log_survival,
    gev_return_level,
)

from geobench.tutorials.settings import read_settings


jax.config.update("jax_enable_x64", True)
HERE = Path(__file__).parent
CONFIG = read_settings(__file__)
CENTRE, REACH = np.array(CONFIG["centre"]), np.array(CONFIG["reach"])


class Group(NamedTuple):
    """The law that the stations come from: a centre and a spread for each of the three numbers."""

    centre: jax.Array  # (3,)
    spread: jax.Array  # (3,)


ALONE = Group(jnp.asarray(CENTRE), jnp.asarray(REACH))


def apart(lat, lon):
    """The distance between every two places, km."""
    a, b = np.radians(np.asarray(lat)), np.radians(np.asarray(lon))
    h = (
        np.sin((a[:, None] - a) / 2) ** 2
        + np.cos(a[:, None]) * np.cos(a) * np.sin((b[:, None] - b) / 2) ** 2
    )
    return 2 * 6371.0 * np.arcsin(np.sqrt(h))


def stations():
    """Where the stations are, the years, and the wettest day of each year in mm: (station, year), nan where there is none."""
    where = pd.read_csv(HERE / "data/stations.csv", index_col="station_id")
    months = pd.read_csv(HERE / "data/months.csv", index_col=["station_id", "year"])
    y = months.max(axis=1).unstack("year").reindex(where.index)
    return where, y.columns.to_numpy(), y.to_numpy()


def coastal(where):
    """Which stations lie near the Mediterranean."""
    lat, lon = np.array(CONFIG["coast"]).T
    away = apart(np.r_[where.lat, lat], np.r_[where.lon, lon])
    return away[: len(where), len(where) :].min(1) < CONFIG["near"]


def neighbours(where):
    """The nearest other station of each one, and how far it is, km."""
    away = apart(where.lat, where.lon)
    np.fill_diagonal(away, np.inf)
    return away.argmin(1), away.min(1)


def made_up(v, y, rng):
    """A network with known numbers `v` (station, 3) and the same gaps as `y`, mm."""
    shape = (len(v), y.shape[1])
    made = gev_icdf(jnp.asarray(rng.random(shape)), *law(jnp.asarray(v)[:, None]))
    return np.where(np.isfinite(y), np.asarray(made), np.nan)


def law(v):
    """Location, scale and shape from the three numbers of a station."""
    a, b, shape = v[..., 0], v[..., 1], v[..., 2]
    return jnp.exp(a), jnp.exp(a + b), shape


def level(v, period=CONFIG["period"]):
    """What a year passes with a chance of 1 / period, mm."""
    return np.asarray(gev_return_level(float(period), *law(jnp.asarray(v))))


def told(draws, axis=0):
    """The median and the ends of the range, on the last axis."""
    return np.moveaxis(np.quantile(draws, CONFIG["ends"], axis=axis), 0, -1)


def curves(v):
    """The return levels of each station, mm: (station, period, median and ends)."""
    return np.stack([told(level(v, T)) for T in CONFIG["periods"]], 1).round(1).tolist()


def log_likelihood(v, y):
    seen = jnp.isfinite(y)
    each = gev_log_prob(jnp.where(seen, y, jnp.exp(v[0])), *law(v))
    return jnp.where(seen, each, 0.0).sum()


def climb(y, group, start=None, steps=CONFIG["steps"]):
    """The top of a station's posterior for a given group, the curvature there, and the evidence by Laplace: Newton with positive curvature and shorter steps."""
    loss = lambda v: (
        0.5 * (((v - group.centre) / group.spread) ** 2).sum() - log_likelihood(v, y)
    )
    grad, bend = jax.grad(loss), jax.hessian(loss)
    halves = jnp.append(0.5 ** jnp.arange(CONFIG["halvings"]), 0.0)

    def step(_, v):
        # measured in units of the group's spread, so that a tiny one does no harm
        s = group.spread
        size, turn = jnp.linalg.eigh(s[:, None] * bend(v) * s)
        size = jnp.maximum(jnp.abs(size), CONFIG["least_curvature"])
        tried = v - halves[:, None] * (s * (turn @ (turn.T @ (s * grad(v)) / size)))
        found = jax.vmap(loss)(tried)
        return tried[jnp.argmin(jnp.where(jnp.isfinite(found), found, jnp.inf))]

    if start is None:
        # a Gumbel around the mean of the record allows every value
        width = jnp.nanstd(y) * jnp.sqrt(6.0) / jnp.pi
        first = jnp.log(jnp.nanmean(y) - jnp.euler_gamma * width)
        start = jnp.array([first, jnp.log(width) - first, 0.0])
        reach = 3 * group.spread  # a number that is almost known starts there
        start = jnp.clip(start, group.centre - reach, group.centre + reach)
    v = jax.lax.fori_loop(0, steps, step, start)
    s = group.spread
    size, turn = jnp.linalg.eigh(s[:, None] * bend(v) * s)
    size = jnp.maximum(size, CONFIG["least_curvature"])
    root = s[:, None] * turn / jnp.sqrt(size)
    # the evidence by Laplace: log ∫ p(y | v) N(v; centre, spread²) dv
    evidence = -loss(v) - 0.5 * jnp.log(size).sum()
    return v, root, evidence


climb_all = jax.jit(jax.vmap(climb, (0, None)))


@partial(jax.jit, static_argnames="many")
def _alone(y, key, prior, many):
    """Draws of one station by itself, exact up to the number of proposals, and what they are worth."""
    v, root, _ = climb(y, prior)
    a, b, c = jax.random.split(key, 3)
    nu, p = CONFIG["tails"], 3
    z = jax.random.normal(a, (CONFIG["proposed"], p))
    t = z / jnp.sqrt(jax.random.chisquare(b, nu, (len(z), 1)) / nu)
    draws = v + t @ root.T
    log_p = jax.vmap(
        lambda u: (
            log_likelihood(u, y)
            - 0.5 * (((u - prior.centre) / prior.spread) ** 2).sum()
        )
    )(draws)
    log_p = jnp.where(jnp.isfinite(log_p), log_p, -jnp.inf)
    w = jax.nn.softmax(log_p + 0.5 * (nu + p) * jnp.log1p((t**2).sum(-1) / nu))
    return draws[jax.random.choice(c, len(z), (many,), p=w)], 1 / (w**2).sum()


def alone(y, seed, prior=ALONE, many=CONFIG["draws"]):
    """Every station by itself: draws (draw, station, number)."""
    keys = jax.random.split(jax.random.PRNGKey(seed), len(y))
    draws, worth = jax.lax.map(
        lambda q: _alone(*q, prior, many), (jnp.asarray(y), keys), batch_size=16
    )
    if worth.min() < CONFIG["least"]:
        raise ValueError(f"a station's draws are worth only {worth.min():.0f}")
    return np.asarray(draws).swapaxes(0, 1)


def score(draws, y):
    """What the draws say about other years: log p(y) in nats and the chance of a wetter day, both averaged over the draws, for (station, year)."""

    @jax.jit
    def one(v, y):
        many = law(v[:, None, :])
        logs = jax.nn.logsumexp(gev_log_prob(y, *many), 0) - jnp.log(len(v))
        return logs, jnp.exp(gev_log_survival(y, *many)).mean(0)

    out = [one(draws[:, i], jnp.asarray(q)) for i, q in enumerate(y)]
    return tuple(np.array([np.asarray(o[k]) for o in out]) for k in (0, 1))

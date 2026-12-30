"""Yearly maxima of many stations: a climate that all of them share, the weather of each summer that they share too, and a slow walk of its own for each station.

    yₜₛ ~ GEV(rₜ + wₜ + dₜₛ, σₛ, ξ),   rₜ = rₜ₋₁ + N(0, s²),   wₜ ~ N(0, τ²),   dₜₛ = dₜ₋₁,ₛ + N(0, k²)

The state of a year is (r, w, d₁ … d_S). It runs through a Kalman filter and a smoother, and a Gaussian stands in for each maximum (expectation propagation, as in `months.py`).
"""

from concurrent.futures import ThreadPoolExecutor
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from laws import ENDS
from pyrox_xtreme.primitives import gev_cdf, gev_log_prob
from scipy.optimize import minimize
from walk import HERE, PERIOD, PRIOR, rate

from geobench.tutorials.settings import read_settings


jax.config.update("jax_enable_x64", True)
CONFIG = read_settings(__file__)
# which of the three sizes a model has: the climate's step, the summer, the station's own step
MODELS = {"both": (1, 1, 1), "shared": (1, 1, 0), "alone": (0, 0, 1)}
STATIONS = HERE.parent / "xev-two-climates/data"  # 9.2 cut them from AEMET's table
EARTH = 6371  # km
FAR = 1e8  # the error variance of a reading that isn't there, °C²


class Settings(NamedTuple):
    scale: jax.Array  # (station,) °C
    shape: jax.Array
    step: jax.Array  # °C a year, of the climate
    summer: jax.Array  # °C, how much the weather of a summer moves all stations
    own: jax.Array  # °C a year, of each station by itself


class Sites(NamedTuple):
    pull: jax.Array  # (year, station) value over variance of a reading
    sure: (
        jax.Array
    )  # (year, station) one over its variance, zero where nothing was read


class Paths(NamedTuple):
    mean: jax.Array  # (year, state)
    spread: jax.Array  # (year, state, state)
    score: jax.Array  # log p(readings)


def unpack(v):
    """From the axis of the search: the logarithms of a common scale, of how much the stations differ, of each station and of the three sizes."""
    middle, differ, shape, *sizes = v[:6]
    scale = jnp.exp(middle + jnp.exp(differ) * v[6:])
    return Settings(scale, shape, *jnp.exp(jnp.stack(sizes)))


def belief(v):
    """log p(settings) on that axis."""
    s, c = unpack(v), CONFIG
    normal = lambda x, m, sd: -0.5 * (((x - m) / sd) ** 2).sum()
    differ = jnp.exp(v[1])
    return (
        normal(v[0], *c["scale"])
        + normal(differ, 0, c["differ"])
        + v[1]
        + normal(v[6:], 0, 1)
        + normal(s.shape, 0, PRIOR["shape"])
        - rate() * (s.step + s.own)
        + v[3]
        + v[5]
        + normal(s.summer, 0, c["summer"])
        + v[4]
    )


def rows(n):
    """What a station sees of the state: the climate, the summer and itself."""
    return jnp.concatenate([jnp.ones((n, 2)), jnp.eye(n)], 1)


def begin(s, base):
    """Before the first year: the climate counts from zero there, so a station's own part holds its level."""
    n = len(base)
    var = jnp.concatenate(
        [jnp.array([0.0]), s.summer[None] ** 2, jnp.full(n, PRIOR["reach"] ** 2)]
    )
    return jnp.concatenate([jnp.zeros(2), base]), jnp.diag(var)


def paths(s, sites, base, smooth=True):
    """Kalman filter and smoother over the years, for Gaussian readings."""
    n = len(base)
    see = rows(n)
    keep = jnp.ones(n + 2).at[1].set(0.0)
    noise = jnp.concatenate(
        [jnp.array([s.step**2, s.summer**2]), jnp.full(n, s.own**2)]
    )
    there = sites.sure > 0
    error = jnp.where(there, 1 / jnp.where(there, sites.sure, 1.0), FAR)
    value = jnp.where(there, sites.pull * error, 0.0)

    def forward(ahead, now):
        mean, spread = ahead
        value, error, there = now
        off = jnp.where(there, value - see @ mean, 0.0)
        across = spread @ see.T
        root = jnp.linalg.cholesky(see @ across + jnp.diag(error))
        half = jax.scipy.linalg.solve_triangular(root, across.T, lower=True)
        white = jax.scipy.linalg.solve_triangular(root, off, lower=True)
        score = -0.5 * white @ white - jnp.log(jnp.diag(root)).sum()
        score = score - 0.5 * n * jnp.log(2 * jnp.pi)
        # a reading that isn't there gives the density of N(0, FAR), taken off again
        score = score + 0.5 * ((~there) * jnp.log(2 * jnp.pi * error)).sum()
        after = mean + half.T @ white, spread - half.T @ half
        following = keep * after[0], keep[:, None] * after[1] * keep + jnp.diag(noise)
        return following, (*after, *following, score)

    _, (mean, spread, m_next, p_next, score) = jax.lax.scan(
        forward, begin(s, base), (value, error, there)
    )
    if not smooth:
        return Paths(mean, spread, score.sum())

    def backward(later, now):
        mean, spread, m_next, p_next = now
        back = jnp.linalg.solve(p_next, keep[:, None] * spread).T
        m = mean + back @ (later[0] - m_next)
        p = spread + back @ (later[1] - p_next) @ back.T
        return (m, p), (m, p)

    last = mean[-1], spread[-1]
    _, (m, p) = jax.lax.scan(
        backward, last, (mean[:-1], spread[:-1], m_next[:-1], p_next[:-1]), reverse=True
    )
    return Paths(
        jnp.concatenate([m, last[0][None]]),
        jnp.concatenate([p, last[1][None]]),
        score.sum(),
    )


def seen_by(path):
    """Mean and variance of each station's location in each year."""
    see = rows(path.mean.shape[1] - 2)
    return path.mean @ see.T, jnp.einsum("si,tij,sj->ts", see, path.spread, see)


def product(y, seen, mean, var, s):
    """Belief times likelihood for each maximum: its mass, mean and variance."""
    reach, many = CONFIG["nodes"]
    grid = jnp.linspace(-reach, reach, int(many))
    shares = jax.nn.log_softmax(-0.5 * grid**2)
    at = mean[..., None] + jnp.sqrt(var)[..., None] * grid
    each = gev_log_prob(y[..., None], at, s.scale[:, None], s.shape)
    each = shares + jnp.where(jnp.isfinite(each), each, -jnp.inf)
    each = jnp.where(seen[..., None], each, shares)
    mass = jax.nn.logsumexp(each, -1)
    w = jnp.exp(each - mass[..., None])
    middle = (w * at).sum(-1)
    return mass, middle, (w * (at - middle[..., None]) ** 2).sum(-1)


def cavity(path, sites):
    """What the other maxima say about each one's location."""
    mean, var = seen_by(path)
    sure = jnp.maximum(1 / var - sites.sure, 1e-3 / var)
    return (mean / var - sites.pull) / sure, 1 / sure


@partial(jax.jit, static_argnames="rounds")
def settle(s, y, seen, base, rounds):
    """The Gaussian readings that stand in for the maxima, after some rounds."""
    guess = 1 / (1.5 * s.scale**2)
    first = Sites(seen * y * guess, seen * jnp.broadcast_to(guess, y.shape))

    def once(sites, _):
        mean, var = cavity(paths(s, sites, base), sites)
        _, middle, less = product(y, seen, mean, var, s)
        sure = jnp.clip(1 / less - 1 / var, 1e-4, None)
        pull = middle / less - mean / var
        new = Sites(seen * pull, seen * sure)
        mixed = jax.tree.map(lambda a, b: 0.3 * a + 0.7 * b, sites, new)
        return mixed, abs(mixed.sure - sites.sure).max()

    return jax.lax.scan(once, first, None, rounds)


def evidence(s, sites, y, seen, base):
    """log p(maxima) by expectation propagation, for readings that have settled: their own slope is zero there."""
    sites = jax.lax.stop_gradient(sites)
    path = paths(s, sites, base)
    mean, var = cavity(path, sites)
    mass, _, _ = product(y, seen, mean, var, s)
    there = sites.sure > 0
    error = 1 / jnp.where(there, sites.sure, 1.0)
    off = sites.pull * error - mean
    stand_in = -0.5 * off**2 / (var + error) - 0.5 * jnp.log(2 * jnp.pi * (var + error))
    return path.score + jnp.where(there, mass - stand_in, 0.0).sum()


@partial(jax.jit, static_argnames="rounds")
@partial(jax.value_and_grad, has_aux=True)
def loss(v, y, seen, base, rounds):
    s = unpack(v)
    sites, change = settle(jax.lax.stop_gradient(s), y, seen, base, rounds)
    return -evidence(s, sites, y, seen, base) - belief(v), change[-1]


def apart(a, b):
    """The distance of two stations, km."""
    east = np.radians(a.lon - b.lon) * np.cos(np.radians(a.lat))
    return EARTH * np.hypot(np.radians(a.lat - b.lat), east)


def data():
    """The stations from north to south, the years, and the maxima as (year, station). Of two that are close, the longer record stays."""
    ids = dict(station_id=str)
    tops = pd.read_csv(STATIONS / "tops.csv", dtype=ids).query("kind == 'heat'")
    where = pd.read_csv(STATIONS / "stations.csv", dtype=ids, index_col="station_id")
    long = tops.groupby("station_id").size().sort_values(ascending=False, kind="stable")
    keep = []
    for i in long.index:
        if all(apart(where.loc[i], where.loc[j]) > CONFIG["apart"] for j in keep):
            keep.append(i)
    where = where.loc[keep].sort_values("lat", ascending=False)
    top = tops.pivot_table(index="year", columns="station_id", values="top")
    return where, top.index.to_numpy(), top[where.index].to_numpy()


def ready(y):
    """The maxima without gaps, where they are, and a first guess of each station's level."""
    seen = np.isfinite(y)
    base = np.nanmean(y, 0)
    return jnp.asarray(np.where(seen, y, base)), jnp.asarray(seen), jnp.asarray(base)


def units(n):
    return np.r_[0.05, 0.3, 0.05, 0.3, 0.2, 0.3, np.full(n, 0.4)]


def climb(y, model):
    """The best settings of a model; a size that it doesn't have stays next to nothing."""
    y, seen, base = ready(y)
    start = np.r_[CONFIG["begin"], np.zeros(y.shape[1])]
    unit, free = units(y.shape[1]), np.ones(len(start), bool)
    for i, has in zip((3, 4, 5), MODELS[model], strict=True):
        if not has:
            start[i], free[i] = np.log(CONFIG["nothing"]), False

    def f(z):
        (value, _), slope = loss(
            jnp.asarray(start + unit * z), y, seen, base, CONFIG["rounds"]
        )
        good = np.isfinite(value) and np.isfinite(slope).all()
        slope = np.where(free, np.asarray(slope) * unit, 0)
        return (float(value), slope) if good else (1e6, 0 * z)

    end = minimize(f, 0 * start, jac=True, method="L-BFGS-B", options=dict(ftol=1e-8))
    return start + unit * end.x


def settled(v, y, seen, base, many, rng):
    """Draws of the settings from the curvature at the best ones."""
    (step, least), unit = CONFIG["curve"], units(y.shape[1])
    slope = lambda z: np.asarray(
        loss(jnp.asarray(v + unit * z), y, seen, base, CONFIG["rounds"])[1] * unit
    )
    with ThreadPoolExecutor(4) as pool:
        rows = pool.map(
            lambda e: (slope(step * e) - slope(-step * e)) / 2 / step, np.eye(len(v))
        )
        curve = np.array(list(rows))
    value, turn = np.linalg.eigh((curve + curve.T) / 2)
    z = rng.normal(size=(many, len(v))) / np.sqrt(np.maximum(value, least))
    return v + unit * (z @ turn.T)


def drawn(s, path, key):
    """One path of the state, from the last year back to the first. `path` is the filter's, not the smoother's."""
    n = path.mean.shape[1]
    keep = jnp.ones(n).at[1].set(0.0)
    noise = jnp.concatenate(
        [jnp.array([s.step**2, s.summer**2]), jnp.full(n - 2, s.own**2)]
    )
    z = jax.random.normal(key, path.mean.shape)
    small = 1e-9 * jnp.eye(n)

    def back(later, now):
        mean, spread, z = now
        ahead = keep[:, None] * spread * keep + jnp.diag(noise)
        gain = jnp.linalg.solve(ahead, keep[:, None] * spread).T
        left = spread - gain @ ahead @ gain.T
        x = mean + gain @ (later - keep * mean)
        x = x + jnp.linalg.cholesky((left + left.T) / 2 + small) @ z
        return x, x

    last = path.mean[-1] + jnp.linalg.cholesky(path.spread[-1] + small) @ z[-1]
    rows = path.mean[:-1], path.spread[:-1], z[:-1]
    _, before = jax.lax.scan(back, last, rows, reverse=True)
    return jnp.concatenate([before, last[None]])


def lifts(s):
    """How far the return level of each station is above its location without the summer: the weather of a summer is averaged."""
    reach, many = CONFIG["nodes"]
    z = jnp.linspace(-reach, reach, int(many))
    share = jax.nn.softmax(-0.5 * z**2)
    axis = jnp.arange(*CONFIG["axis"])
    below = gev_cdf(
        axis[:, None, None], s.summer * z[:, None], s.scale, s.shape
    )  # (height, summer, station)
    whole = jnp.einsum("z,xzs->xs", share, below)
    return jax.vmap(lambda c: jnp.interp(1 - 1 / PERIOD, c, axis), 1)(whole)


def pictures(v, y, rng, seed):
    """Paths and return levels for draws of the settings: the place of each station without the weather of the summer, that weather, the return level, and the settings."""
    y, seen, base = ready(y)
    draws = settled(v, y, seen, base, int(CONFIG["draws"]), rng)
    copies = int(CONFIG["copies"])

    @jax.jit
    def one(v, key):
        s = unpack(v)
        sites, _ = settle(s, y, seen, base, CONFIG["rounds"])
        path = paths(s, sites, base, smooth=False)
        x = jax.vmap(lambda k: drawn(s, path, k))(jax.random.split(key, copies))
        sizes = jnp.array([s.step, s.summer, s.own, s.shape])
        return x[..., :1] + x[..., 2:], x[..., 1], lifts(s), sizes, s.scale

    keys = jax.random.split(jax.random.PRNGKey(seed), len(draws))
    place, summer, up, sizes, scale = (
        np.asarray(v)
        for v in jax.lax.map(lambda a: one(*a), (jnp.asarray(draws), keys))
    )
    place = place.reshape(-1, *place.shape[2:])  # (draw, year, station)
    level = place + np.repeat(up, copies, 0)[:, None]
    return place, level, summer.reshape(-1, summer.shape[-1]), sizes, scale


def split(place):
    """The mean of the stations, counted from its mean over the years, and what each station does beyond it."""
    centred = place - place.mean(1, keepdims=True)
    region = centred.mean(2)
    return region, centred - region[..., None]


def ranges(values):
    return np.moveaxis(np.quantile(np.asarray(values), ENDS, axis=0), 0, -1).tolist()

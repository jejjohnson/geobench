"""The quakes of Central Italy, the likelihood of a Hawkes process with any kernel, and how to make its events.

Each kernel is a number of children n times a law G of the delay: φ(s) = n G′(s). Times are in days.
"""

from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from geobench.tutorials.settings import read_settings


jax.config.update("jax_enable_x64", True)
HERE = Path(__file__).parent
CONFIG = read_settings(__file__)
ENDS = (0.5, (1 - CONFIG["inside"]) / 2, (1 + CONFIG["inside"]) / 2)
DAYS, SEEN = float(CONFIG["days"]), float(CONFIG["seen"])
START = pd.Timestamp(CONFIG["start"])


def triple(values):
    """The median and the 90 % range."""
    return np.quantile(values, ENDS).tolist()


def one_each(days):
    """The times without those that come too soon after the last one that was kept."""
    keep, last = [], -np.inf
    for day in days:
        if day - last > CONFIG["apart"] / 86400:
            keep.append(day)
            last = day
    return np.array(keep)


def table_of_quakes():
    table = pd.read_csv(HERE / "data/quakes.csv", parse_dates=["time"])
    table["day"] = (table.time - START).dt.total_seconds() / 86400
    return table


def quakes(magnitude=CONFIG["magnitude"]):
    """The times of the quakes from this magnitude on, in days since the start."""
    table = table_of_quakes()
    return one_each(table.day[table.mw >= magnitude])


class Kernel(NamedTuple):
    """The law of the delay between a quake and the ones it sets off. `p` holds its numbers, after the background and the number of children."""

    density: Callable
    before: Callable  # the share of the children that have come after s days, with NumPy or with JAX
    delay: Callable  # the delay that a share u of the children stay below


KERNELS = {
    "constant": None,
    "yesterday": Kernel(
        lambda s, p: (s < CONFIG["window"]) / CONFIG["window"],
        lambda s, p, lib: lib.clip(s / CONFIG["window"], 0, 1),
        lambda u, p: u * CONFIG["window"],
    ),
    # its number is the mean delay
    "exponential": Kernel(
        lambda s, p: jnp.exp(-s / p[0]) / p[0],
        lambda s, p, lib: -lib.expm1(-s / p[0]),
        lambda u, p: -p[0] * np.log1p(-u),
    ),
    # two mean delays, and how many children have the first one for each child that has the second
    "two": Kernel(
        lambda s, p: (
            (p[2] * jnp.exp(-s / p[0]) / p[0] + jnp.exp(-s / p[1]) / p[1]) / (1 + p[2])
        ),
        lambda s, p, lib: (
            1 - (p[2] * lib.exp(-s / p[0]) + lib.exp(-s / p[1])) / (1 + p[2])
        ),
        None,  # no page makes events with it
    ),
    # Omori and Utsu: φ(s) = K / (c + s)^(1 + θ), with n = K / (θ c^θ). Its numbers are c and θ
    "power": Kernel(
        lambda s, p: p[1] / p[0] * (1 + s / p[0]) ** (-1 - p[1]),
        lambda s, p, lib: -lib.expm1(-p[1] * lib.log1p(s / p[0])),
        lambda u, p: p[0] * np.expm1(-np.log1p(-u) / p[1]),
    ),
}


def rate_at(kernel, p, when, times):
    """λ(t) at each time of `when`, from the quakes before it."""
    if KERNELS[kernel] is None:
        return jnp.full(len(when), p[0])
    gap = jnp.asarray(when)[:, None] - jnp.asarray(times)[None]
    past = gap > 0
    each = KERNELS[kernel].density(jnp.where(past, gap, 1.0), p[2:])
    return p[0] + p[1] * jnp.where(past, each, 0.0).sum(1)


def expected_until(kernel, p, when, times):
    """Λ(t), the quakes that the model expects from time 0 until each time of `when`."""
    when = jnp.asarray(when, float)
    if KERNELS[kernel] is None:
        return p[0] * when
    gap = when[:, None] - jnp.asarray(times)[None]
    past = gap > 0
    each = KERNELS[kernel].before(jnp.where(past, gap, 1.0), p[2:], jnp)
    return p[0] * when + p[1] * jnp.where(past, each, 0.0).sum(1)


def log_likelihood(kernel, p, times, start, end):
    """Σ log λ(t) − ∫ λ over the quakes and the days from start to end. The ones before the start only count as the past: pyrox-xtreme's likelihoods, which `check_hawkes.py` compares with this one, always start at time 0."""
    inside = (times >= start) & (times < end)
    logs = jnp.where(inside, jnp.log(rate_at(kernel, p, times, times)), 0.0)
    ends = expected_until(kernel, p, jnp.array([start, end]), times)
    return logs.sum() - (ends[1] - ends[0])


def best(kernel, times, end):
    """The most likely numbers, with a weak prior so that a short record can't send one to infinity."""
    start = np.log(np.array(CONFIG["start_at"][kernel], float))
    times = jnp.asarray(times[times < end])

    @jax.jit
    @jax.value_and_grad
    def loss(q):
        prior = 0.5 * (((q - start) / CONFIG["reach"]) ** 2).sum()
        return prior - log_likelihood(kernel, jnp.exp(q), times, 0.0, end)

    found = minimize(lambda q: [np.asarray(v) for v in loss(q)], start, jac=True)
    return np.exp(found.x)


def newton(loss, start, steps, halvings, flat):
    """The minimum of a loss of a few numbers, which can run for many records at once, and the steepest slope that is left there."""

    def step(q, _):
        slope, bend = jax.grad(loss)(q), jax.hessian(loss)(q)
        size, turn = jnp.linalg.eigh(bend)
        # downhill also where the loss bends the wrong way, and no step longer than 1
        move = turn @ ((turn.T @ slope) / jnp.maximum(jnp.abs(size), flat))
        move = move / jnp.maximum(1.0, jnp.abs(move).max())
        tries = q - move * 0.5 ** jnp.arange(halvings)[:, None]
        return tries[jnp.nanargmin(jax.vmap(loss)(tries))], None

    q, _ = jax.lax.scan(step, start, None, length=steps)
    return q, jnp.abs(jax.grad(loss)(q)).max()


def padded(copy, time, copies, room, filler):
    """Made records as rows of one length: the times, then the filler."""
    n = np.bincount(copy, minlength=copies)
    if n.max() > room:
        raise ValueError("a made record has more events than places")
    times = np.full((copies, room), float(filler))
    times[copy, np.arange(len(copy)) - np.repeat(np.cumsum(n) - n, n)] = time
    return times, np.arange(room) < n[:, None]


def make(kernel, p, start, end, copies, rng, past=()):
    """Events between start and end for many copies at once, family by family: `(copy, time)`.

    First the background, and the children that the quakes of the past still have to come. Then the children of those, and so on. `p` is one set of numbers, or a column of them for each copy.
    """
    law, past = KERNELS[kernel], np.asarray(past, float)
    p = np.asarray(p, float).reshape(len(p), -1) * np.ones(copies)
    many = rng.poisson(p[0] * (end - start))
    copy = np.repeat(np.arange(copies), many)
    time = rng.uniform(start, end, len(copy))
    all_of = [(copy, time)]

    def children(of, born):
        """How many each event still has until the end, and when."""
        own = p[:, of]
        done = law.before(np.maximum(start - born, 0), own[2:], np)
        until = law.before(end - born, own[2:], np)
        n = rng.poisson(own[1] * (until - done))
        u = np.repeat(done, n) + np.repeat(until - done, n) * rng.random(n.sum())
        when = np.repeat(born, n) + law.delay(u, np.repeat(own[2:], n, axis=1))
        return np.repeat(of, n), when

    if law is not None:
        old = children(np.repeat(np.arange(copies), len(past)), np.tile(past, copies))
        new = np.concatenate([copy, old[0]]), np.concatenate([time, old[1]])
        all_of = [new]
        while len(new[0]):
            new = children(*new)
            all_of.append(new)
    copy, time = (np.concatenate(part) for part in zip(*all_of, strict=True))
    order = np.lexsort((time, copy))
    return copy[order], time[order]


def counted(copy, time, copies, edges):
    """How many events each copy has between the edges: a row for each copy."""
    place = np.searchsorted(edges, time, side="right") - 1
    good = (place >= 0) & (place < len(edges) - 1)
    out = np.zeros((copies, len(edges) - 1), int)
    np.add.at(out, (copy[good], place[good]), 1)
    return out

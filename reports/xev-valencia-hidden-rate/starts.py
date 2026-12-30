"""A rate that follows a differential equation through each year of València: the years share one equation, and only the start of each year is hidden.

The state z has two numbers. Within a year dz/dt = f(z, t), with f a small network, and the log-rate is a season plus a weighted sum of z. The start is standard normal. Since it has two numbers, a grid adds up all starts, and one set of solutions serves all years. A fit uses a coarse grid, and everything that is scored a fine one.
"""

from functools import partial

import diffrax
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pandas as pd
from rain import log_chances, season

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
DAYS = 365
TIMES = (np.arange(DAYS) + 0.5) / DAYS


class Year(eqx.Module):
    """The season, the equation of the state, and what the state does to the log-rate."""

    level: jax.Array
    beta: jax.Array
    field: eqx.nn.MLP
    out: jax.Array
    kind: str = eqx.field(static=True)

    def __init__(self, key, kind, level):
        a, b = jax.random.split(key)
        self.level, self.beta = jnp.array(level), jnp.zeros(6)
        self.field = eqx.nn.MLP(4, 2, CONFIG["width"], CONFIG["depth"], jnp.tanh, key=a)
        self.out = CONFIG["first_out"] * jax.random.normal(b, (2,))
        self.kind = kind

    def path(self, start):
        """The state on each day of a year, for one start."""

        def slope(t, z, _):
            turn = 2 * jnp.pi * t
            return self.field(jnp.array([*z, jnp.cos(turn), jnp.sin(turn)]))

        return diffrax.diffeqsolve(
            diffrax.ODETerm(slope),
            diffrax.Tsit5(),
            0.0,
            1.0,
            1 / CONFIG["steps"],
            start,
            saveat=diffrax.SaveAt(ts=jnp.asarray(TIMES)),
        ).ys

    def log_rate(self, starts, waves):
        """The log-rate of each day, for some starts."""
        still = self.level + waves @ self.beta
        if self.kind == "season":
            return jnp.broadcast_to(still, (len(starts), DAYS))
        if self.kind == "level":  # one number for the whole year
            return still + starts[:, :1] * self.out[0]
        return still + jax.vmap(self.path)(starts) @ self.out


def rule(nodes, reach):
    """An even grid of starts up to `reach` in both directions, and the logarithms of the weights of a standard normal law on it."""
    x = np.linspace(-reach, reach, nodes)
    starts = np.stack(np.meshgrid(x, x, indexing="ij"), -1).reshape(-1, 2)
    log_weights = -0.5 * (starts**2).sum(1)
    return starts, log_weights - np.log(np.exp(log_weights).sum())


STARTS, LOG_WEIGHTS = rule(CONFIG["nodes"], CONFIG["reach"])


def for_all_starts(year, waves, nodes, reach):
    """The log-rate for each start of a fine rule, a thousand starts at a time, and the logarithms of the weights."""
    starts, log_weights = rule(nodes, reach)
    solve = eqx.filter_jit(lambda year, z: year.log_rate(z, waves))
    parts = [solve(year, z) for z in np.array_split(starts, CONFIG["parts"])]
    return starts, np.concatenate(parts), log_weights


def log_likes(log_rate, counts, there, wet):
    """The log-probability of each day of each year for each start: a count of events, or only whether there was one."""
    rate = jnp.exp(log_rate)[:, None]
    if wet:
        each = log_chances(rate, counts)
    else:
        each = counts * log_rate[:, None] - rate - jax.lax.lgamma(counts + 1.0)
    return jnp.where(there, each, 0.0)


def log_years(year, waves, counts, there, wet):
    """The log-probability of each year, with its start summed out."""
    each = log_likes(year.log_rate(STARTS, waves), counts, there, wet).sum(2)
    return jax.nn.logsumexp(each + LOG_WEIGHTS[:, None], 0)


@eqx.filter_jit
def trained(key, kind, waves, counts, there, wet):
    """The most likely equation, by Adam."""
    level = jnp.log(jnp.where(there, counts, 0.0).sum() / there.sum())
    year = Year(key, kind, level)
    params, still = eqx.partition(year, eqx.is_inexact_array)
    plan = optax.cosine_decay_schedule(CONFIG["rate"], CONFIG["updates"])
    adam = optax.adam(plan)

    def loss(params):
        lost = sum((v**2).sum() for v in jax.tree.leaves((params.field, params.out)))
        lost = 0.5 * (lost + (params.beta**2).sum())
        year = eqx.combine(params, still)
        return lost - log_years(year, waves, counts, there, wet).sum()

    def update(state, _):
        params, memory = state
        value, slope = jax.value_and_grad(loss)(params)
        change, memory = adam.update(slope, memory)
        return (optax.apply_updates(params, change), memory), value

    (params, _), values = jax.lax.scan(
        update, (params, adam.init(params)), None, CONFIG["updates"]
    )
    return eqx.combine(params, still), values


def seasons():
    """The waves of the season on each day of a year without 29 February."""
    return season(pd.date_range("2001-01-01", periods=DAYS))


def by_year(values, index):
    """A daily series as a table, a row for each year, without 29 February."""
    keep = ~((index.month == 2) & (index.day == 29))
    return np.asarray(values)[keep].reshape(-1, DAYS)


def made_rate(events, late, wet):
    """The rate of made years whose season is `late` by so many standard deviations, and stronger by `wet` of them. A year with 0 and 0 has so many events."""
    m, day = CONFIG["made"], np.arange(DAYS) + 0.5
    late, wet = np.reshape(late, (-1, 1)), np.reshape(wet, (-1, 1))
    peak = lambda middle: m["high"] * np.exp(-0.5 * ((day - middle) / m["width"]) ** 2)
    rate = np.exp(peak(m["middle"] + m["shift"] * late) + m["swing"] * wet)
    return events * rate / np.exp(peak(m["middle"])).sum()


def made(rng, years, events):
    """Made years with a wet season that comes early or late, and is strong or weak: the counts of each day, and the rate."""
    rate = made_rate(events, rng.normal(size=years), rng.normal(size=years))
    return rng.poisson(rate).astype(float), rate


class Reader(eqx.Module):
    """A second equation that reads the count of the events so far and ends with a Gaussian for the start."""

    field: eqx.nn.MLP
    out: eqx.nn.Linear

    def __init__(self, key):
        a, b = jax.random.split(key)
        c = CONFIG["reader"]
        self.field = eqx.nn.MLP(c["state"] + 3, c["state"], c["width"], 1, key=a)
        self.out = eqx.nn.Linear(c["state"], 4, key=b)

    def __call__(self, counts, usual):
        """The mean and the logarithm of the spread of the start, from the counts of a year."""
        so_far = jnp.concatenate([jnp.zeros(1), jnp.cumsum(counts)]) / usual
        at = jnp.linspace(0.0, 1.0, DAYS + 1)

        def slope(t, h, _):
            turn = 2 * jnp.pi * t
            seen = jnp.array([jnp.interp(t, at, so_far), jnp.cos(turn), jnp.sin(turn)])
            return self.field(jnp.concatenate([h, seen]))

        end = diffrax.diffeqsolve(
            diffrax.ODETerm(slope),
            diffrax.Tsit5(),
            0.0,
            1.0,
            1 / CONFIG["steps"],
            jnp.zeros(CONFIG["reader"]["state"]),
        ).ys[-1]
        both = self.out(end)
        return both[:2], both[2:]


@eqx.filter_jit
def taught(key, year, waves):
    """A reader taught on years that the fitted equation makes: each comes with its start, so the most likely Gaussian for it can be learned."""
    c = CONFIG["reader"]
    first, key = jax.random.split(key)
    params, still = eqx.partition(Reader(first), eqx.is_inexact_array)
    plan = optax.cosine_decay_schedule(c["rate"], c["updates"])
    adam = optax.chain(optax.clip_by_global_norm(c["clip"]), optax.adam(plan))
    usual = jnp.exp(year.log_rate(jnp.zeros((1, 2)), waves)).sum()

    def loss(params, key):
        a, b = jax.random.split(key)
        starts = jax.random.normal(a, (c["years"], 2))
        rate = jnp.exp(year.log_rate(starts, waves))
        counts = jax.random.poisson(b, rate).astype(float)
        read = eqx.combine(params, still)
        mean, log_s = jax.vmap(read, (0, None))(counts, usual)
        return (0.5 * ((starts - mean) / jnp.exp(log_s)) ** 2 + log_s).sum(1).mean()

    def update(state, key):
        params, memory = state
        value, slope = jax.value_and_grad(loss)(params, key)
        change, memory = adam.update(slope, memory)
        return (optax.apply_updates(params, change), memory), value

    keys = jax.random.split(key, c["updates"])
    (params, _), values = jax.lax.scan(update, (params, adam.init(params)), keys)
    return eqx.combine(params, still), usual, values


def bound(year, waves, counts, mean, log_s):
    """The bound on the log-probability of a year for a Gaussian law of its start, the ELBO."""
    there = jnp.ones((1, DAYS), bool)
    starts = mean + jnp.exp(log_s) * STARTS
    each = log_likes(year.log_rate(starts, waves), counts[None], there, False)
    prior = -0.5 * (starts**2).sum(1) - jnp.log(2 * jnp.pi)
    law = -0.5 * (STARTS**2).sum(1) - log_s.sum() - jnp.log(2 * jnp.pi)
    return jnp.exp(LOG_WEIGHTS) @ (each.sum((1, 2)) + prior - law)

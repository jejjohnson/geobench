"""Histories of a methane source, drawn from what a few looks saw: when it was off, and at which rate it was on. The chain of chapter 20, with hours between the looks."""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from chain import LEVELS, filtered, log_shares, sources_of, told
from looks import Panel


RATES = jnp.append(0.0, LEVELS)  # kg/h, of each state


def with_hours(looks, every):
    """The looks of each source among even points in time, at which nobody looks.

    Returns:
        The panel, which places are looks, and the hours that each point stands for.
    """
    first, last = looks.days[looks.real].min(), looks.days[looks.real].max()
    even = np.arange(first, last + every / 24, every / 24)
    S = len(looks.days)
    days = np.where(looks.real, looks.days, last)
    all_days = np.c_[days, np.tile(even, (S, 1))]
    order = np.argsort(all_days, 1, kind="stable")
    take = lambda a, empty: np.take_along_axis(np.c_[a, np.full((S, len(even)), empty)], order, 1)
    days = np.take_along_axis(all_days, order, 1)
    is_look = take(looks.real, False)
    gaps = np.diff(days, axis=1) * 24
    hours = 0.5 * (np.c_[gaps, np.zeros(S)] + np.c_[np.zeros(S), gaps])
    panel = Panel(days, take(looks.seen, False), take(looks.log_rate, np.nan), take(looks.log_wind, 0.0), np.ones_like(is_look))
    return panel, is_look, hours


def given(q, panel, is_look):
    """p(what a look gave | state), and 1 at the points where nobody looked."""
    out = told(q, panel)
    blank = lambda p: jnp.where(jnp.asarray(is_look)[..., None], p, 1.0)
    return out._replace(given=blank(out.given), empty=blank(out.empty))


def history(q, key, days, looks):
    """One history of one source given its looks: the kind, and the state at each point."""
    real = jnp.ones(len(days), bool)
    chains = sources_of(q)
    logs, after = jax.vmap(lambda s: filtered(s, days, looks, real))(chains)
    pick, end, back = jax.random.split(key, 3)
    kind = jax.random.categorical(pick, log_shares(q) + logs)
    source = jax.tree.map(lambda a: a[kind], chains)
    after = after[kind]
    last = jax.random.categorical(end, jnp.log(after[-1]))

    def step(state, x):
        p, gap, key = x
        before = jax.random.categorical(key, jnp.log(p * source.transition_matrix(gap)[:, state]))
        return before, before

    keys = jax.random.split(back, len(days) - 1)
    _, states = jax.lax.scan(step, last, (after[:-1], jnp.diff(days), keys), reverse=True)
    return kind, jnp.append(states, last)


@partial(jax.jit, static_argnames="blind")
def histories(q, key, panel, is_look, blind=False):
    """One history of every source; `blind` leaves the looks out, for made sources."""
    looks = given(q, panel, is_look).given
    looks = jnp.ones_like(looks) if blind else looks
    keys = jax.random.split(key, len(panel.days))
    return jax.vmap(partial(history, q))(keys, jnp.asarray(panel.days), looks)


@jax.jit
def looked(q, key, states, log_wind):
    """What looks at these states give: seen or not, and the logarithm of the rate that is read."""
    a, b = jax.random.split(key)
    m = jnp.log(jnp.maximum(RATES[states], 1e-9)) + jnp.exp(q["read"]) * jax.random.normal(a, states.shape)
    half = q["half"] + q["power"] * log_wind
    chance = jax.nn.sigmoid(q["ceiling"]) * jax.scipy.special.ndtr((m - half) / jnp.exp(q["blur"]))
    return (states > 0) & (jax.random.uniform(b, states.shape) < chance), m


def made(q, key, panel, is_look):
    """Made sources, looked at when the real ones were: drawn again until each is seen once.

    Returns:
        The panel with what the looks gave, and the true states.
    """
    S = len(panel.days)
    seen, logs = np.zeros(is_look.shape, bool), np.full(is_look.shape, np.nan)
    states = np.zeros(is_look.shape, int)
    left = np.ones(S, bool)
    while left.any():
        key, a, b = jax.random.split(key, 3)
        _, s = histories(q, a, panel, is_look, blind=True)
        hit, m = (np.asarray(v) for v in looked(q, b, s, jnp.asarray(panel.log_wind)))
        hit = hit & is_look
        new = left & hit.any(1)
        states[new], seen[new], logs[new] = np.asarray(s)[new], hit[new], np.where(hit, m, np.nan)[new]
        left &= ~new
    return panel._replace(seen=seen, log_rate=logs), states


def total(states, hours):
    """The methane of each history, in tonnes."""
    return (np.asarray(RATES)[np.asarray(states)] * hours).sum(-1) / 1000


def simple(seen, log_rate, is_look, hours):
    """Two sums that need no chain: the mean of the rates seen times the whole time, and the same times the share of looks that saw something."""
    rate = np.where(seen & np.isfinite(log_rate), np.exp(np.nan_to_num(log_rate)), np.nan)
    known = np.isfinite(rate).sum(1)
    # a few sources were seen, but never with a rate: they get the mean of all
    mean = np.where(known > 0, np.nansum(rate, 1) / np.maximum(known, 1), np.nanmean(rate))
    share = seen.sum(1) / is_look.sum(1)
    whole = hours.sum(1) / 1000
    return mean * whole, mean * whole * share


def one_of(draws, i):
    return {k: jnp.asarray(v[i]) for k, v in draws.items()}


def many_histories(draws, take, key, looks, is_look):
    """A history of each source for each draw of the numbers. (draw, source, point)"""
    states, kinds = [], []
    for i, k in zip(take, jax.random.split(key, len(take)), strict=True):
        kind, s = histories(one_of(draws, i), k, looks, is_look)
        kinds.append(np.asarray(kind))
        states.append(np.asarray(s).astype(np.int8))
    return np.array(kinds), np.array(states)

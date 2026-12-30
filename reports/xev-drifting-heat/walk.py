"""A GEV whose location walks: ηₜ = ηₜ₋₁ + εₜ, εₜ ~ N(0, s²), with the filter and the smoother on a grid.

The location of a year is one number, so its whole distribution fits on a grid, and Bayes' rule is a product and a sum. The scale, the shape and the step size s don't change with time: each combination of them has its own filter, and the chance that it gave to the years so far is its weight. Nothing is approximated but the integrals.
"""

from functools import partial
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from laws import CONFIG as LAWS, ENDS
from pyrox_xtreme.primitives import gev_log_prob, gev_return_level

from geobench.tutorials.settings import read_settings


jax.config.update("jax_enable_x64", True)
HERE = Path(__file__).parent
CONFIG = read_settings(__file__)
PRIOR, PERIOD = LAWS["prior"], float(LAWS["period"])


class Grid(NamedTuple):
    places: jax.Array  # (place,) °C, evenly spaced
    scale: jax.Array  # (law,) °C
    shape: jax.Array  # (law,)
    steps: jax.Array  # (step,) °C a year, zero for a location that stands still
    first: jax.Array  # (place,) the prior of the first year's location
    laws: jax.Array  # (law,) log prior of a scale and a shape
    belief: jax.Array  # (step,) log prior of the step size


class Passed(NamedTuple):
    """What a pass over the years says, a row a year."""

    place: jax.Array  # (step, year, place) the location, given the step size
    level: jax.Array  # (step, year, height) the return level, given the step size
    evidence: jax.Array  # (step, year) log p(years so far | step size)
    laws: jax.Array  # (step, law) after the last year, given the step size


def rate():
    """Of the exponential prior of the step size: a penalised-complexity prior."""
    above, chance = CONFIG["large"]
    return -np.log(chance) / above


def grid(thin=1, steps=None):
    """The grid of the page, or every `thin`-th value of its axes, or some step sizes only."""
    low, high, gap = CONFIG["places"]
    places = np.arange(low, high, gap)
    scales = np.geomspace(*CONFIG["scales"][:2], int(CONFIG["scales"][2]))[::thin]
    shapes = np.linspace(*CONFIG["shapes"][:2], int(CONFIG["shapes"][2]))[::thin]
    if steps is None:
        some = np.geomspace(*CONFIG["steps"][:2], int(CONFIG["steps"][2]))[::thin]
        steps = np.r_[0.0, some]
        # a step of zero stands for the ones below the first: from 0 to the middle, in the logarithm, of the first two
        edges = np.r_[
            0.0,
            np.sqrt(some[0] * 0.5 * some[0]),
            np.sqrt(some[1:] * some[:-1]),
            some[-1] ** 2 / np.sqrt(some[-1] * some[-2]),
        ]
        belief = np.log(np.exp(-rate() * edges[:-1]) - np.exp(-rate() * edges[1:]))
    else:
        steps = np.asarray(steps, float)
        belief = np.zeros(len(steps))
    scale, shape = (v.ravel() for v in np.meshgrid(scales, shapes, indexing="ij"))
    first = np.exp(-0.5 * ((places - PRIOR["centre"]) / PRIOR["reach"]) ** 2)
    # the scales are even in the logarithm: a density per °C times the width of a cell
    laws = -0.5 * (scale / PRIOR["spread"]) ** 2 + np.log(scale)
    laws = laws - 0.5 * (shape / PRIOR["shape"]) ** 2
    return Grid(
        *map(
            jnp.asarray,
            (
                places,
                scale,
                shape,
                steps,
                first / first.sum(),
                laws - np.logaddexp.reduce(laws),
                belief,
            ),
        )
    )


def heights(g):
    """The axis of the return levels: the one of the location, and on."""
    low, _, gap = CONFIG["places"]
    return low + gap * jnp.arange(len(g.places) + int(CONFIG["levels"] / gap))


def moves(g, step):
    """p(next place | place), a row for each place to start from."""
    apart = g.places[:, None] - g.places
    chance = jnp.exp(-0.5 * (apart / jnp.where(step > 0, step, 1.0)) ** 2)
    chance = chance / chance.sum(1, keepdims=True)
    return jnp.where(step > 0, chance, jnp.eye(len(g.places)))


def fits(y, seen, g):
    """p(y | place, law): (law, place), and ones for a year that isn't seen."""
    each = gev_log_prob(y, g.places, g.scale[:, None], g.shape[:, None])
    return jnp.where(seen, jnp.exp(jnp.where(jnp.isfinite(each), each, -jnp.inf)), 1.0)


def raised(belief, up, g):
    """The distribution of location + up, up being one number a law: (height,)."""
    gap = g.places[1] - g.places[0]
    whole = jnp.floor(up / gap)
    part = (up / gap - whole)[:, None]
    at = whole.astype(int)[:, None] + jnp.arange(len(g.places))
    empty = jnp.zeros(len(heights(g)))
    return empty.at[at].add(belief * (1 - part)).at[at + 1].add(belief * part)


@partial(jax.jit, static_argnames=("smooth", "every"))
def walked(y, seen, g, period=PERIOD, smooth=True, every=True):
    """Pass over the years: with `smooth`, each year knows all the others, and without it only those before it and itself. Without `every` only the last year is kept."""
    up = gev_return_level(period, 0.0, g.scale, g.shape)

    def summary(belief, given):
        both = belief * jax.nn.softmax(given)[:, None]
        return both.sum(0), raised(both, up, g)

    def one(step):
        go = moves(g, step)

        def forward(carry, now):
            belief, total = carry
            ahead = belief @ go
            joint = ahead * fits(*now, g)
            part = joint.sum(1)
            belief = joint / jnp.where(part > 0, part, 1.0)[:, None]
            total = total + jnp.log(part)
            kept = (belief, total) if every else None
            return (belief, total), kept

        begin = jnp.broadcast_to(g.first, (len(g.scale), len(g.places)))
        # the first year is not moved: its prior is the one of the page
        joint = begin * fits(y[0], seen[0], g)
        part = joint.sum(1)
        belief = joint / jnp.where(part > 0, part, 1.0)[:, None]
        carry = belief, g.laws + jnp.log(part)
        last, kept = jax.lax.scan(forward, carry, (y[1:], seen[1:]))
        if not every:
            place, level = summary(*last)
            return Passed(
                place[None],
                level[None],
                jax.nn.logsumexp(last[1])[None],
                jax.nn.softmax(last[1]),
            )
        beliefs = jnp.concatenate([carry[0][None], kept[0]])
        totals = jnp.concatenate([carry[1][None], kept[1]])
        evidence = jax.nn.logsumexp(totals, axis=1)
        if not smooth:
            place, level = jax.lax.map(lambda v: summary(*v), (beliefs, totals))
            return Passed(place, level, evidence, jax.nn.softmax(totals[-1]))

        def backward(later, now):
            belief, y_next, seen_next = now
            back = (later * fits(y_next, seen_next, g)) @ go.T
            back = back / jnp.maximum(back.max(1, keepdims=True), 1e-300)
            joint = belief * back
            total = joint.sum(1, keepdims=True)
            return back, summary(joint / jnp.where(total > 0, total, 1.0), totals[-1])

        end = summary(beliefs[-1], totals[-1])
        ones = jnp.ones_like(begin)
        rows = beliefs[:-1], y[1:], seen[1:]
        _, before = jax.lax.scan(backward, ones, rows, reverse=True)
        place, level = (
            jnp.concatenate([a, b[None]]) for a, b in zip(before, end, strict=True)
        )
        return Passed(place, level, evidence, jax.nn.softmax(totals[-1]))

    return jax.lax.map(one, g.steps)


def weights(evidence, g):
    """p(step size | years so far): (step, year)."""
    return jax.nn.softmax(evidence + g.belief[:, None], axis=0)


def told(axis, chance, shares=ENDS):
    """Quantiles of a distribution on an even grid, along its last axis: (..., share)."""
    gap, total = axis[1] - axis[0], np.cumsum(np.asarray(chance), -1)
    total = total / total[..., -1:]
    flat = [
        np.interp(shares, row, np.asarray(axis) + gap / 2)
        for row in total.reshape(-1, total.shape[-1])
    ]
    return np.array(flat).reshape(*total.shape[:-1], len(shares))


def curves(passed, g, smooth=True):
    """The location and the return level of each year with their ranges, with every step size weighed: after all years if `smooth`, else after each one."""
    w = np.asarray(weights(passed.evidence, g))
    w = np.broadcast_to(w[:, -1:], w.shape) if smooth else w
    mix = lambda values: np.einsum("st,stx->tx", w, np.asarray(values))
    return dict(
        location=told(g.places, mix(passed.place)).tolist(),
        level=told(heights(g), mix(passed.level)).tolist(),
    )


def scores(passed, g):
    """log p(year | the years before it), nats: what the filter gave to each year before it came. The first is None's."""
    total = np.asarray(
        jax.nn.logsumexp(
            passed.evidence + jax.nn.log_softmax(g.belief)[:, None], axis=0
        )
    )
    return np.diff(total)

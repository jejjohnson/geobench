"""Quakes that came minus quakes that were expected: in cells of the map, in spans of the year, and by the direction and the distance from their parents.

The largest quakes are taken as they came. Only the ones below `given` are counted and made.
"""

import jax
import jax.numpy as jnp
import numpy as np
from etas import (
    AREA,
    MODELS,
    SMALLEST,
    WINDOW,
    Quakes,
    come,
    filled,
    fitted,
    laws,
    make,
    pairs,
)
from quakes import DAYS
from scipy.optimize import brentq

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
GIVEN = CONFIG["given"] - SMALLEST
SPANS = np.linspace(0.0, DAYS, CONFIG["spans"] + 1)
EDGES = [np.arange(low, high + 1e-6, CONFIG["cell"]) for low, high in WINDOW]
_u = (np.arange(CONFIG["points"]) + 0.5) / CONFIG["points"]
_turn = 2 * np.pi * (np.arange(CONFIG["points"]) * (np.sqrt(5) - 1) / 2 % 1)


def fit_small(model, quakes, start):
    """The most likely numbers for the small quakes, given the large ones."""
    return fitted(
        model, filled(quakes, 0.0, DAYS, counts=quakes.size < GIVEN), np.asarray(start)
    )


def clouds(model, q, sizes):
    """Points that share out the cloud of a quake evenly, and the numbers of its law: [size, point, axis]."""
    law = laws(model, jnp.asarray(q), jnp.asarray(sizes))
    left = np.log1p(-_u)
    normal = "cloud" not in MODELS[model]
    far = -2 * left if normal else np.expm1(-left / float(law.rho))
    far = np.sqrt(far * np.asarray(law.wide)[:, None])
    s, turn = float(law.stretch), float(law.turn)
    along, across = far * np.cos(_turn) * np.sqrt(s), far * np.sin(_turn) / np.sqrt(s)
    east = along * np.sin(turn) + across * np.cos(turn)
    return np.stack([east, along * np.cos(turn) - across * np.sin(turn)], -1), law


def sector(move):
    """Which part of the half circle a move goes to, from north over east: 0 is centred on north."""
    n = CONFIG["sectors"]
    angle = np.arctan2(move[..., 0], move[..., 1]) % np.pi
    return np.floor(angle / np.pi * n + 0.5).astype(int) % n


def ring(move):
    """Which ring around the parent. The window ends before the last one does."""
    far = np.hypot(*np.moveaxis(move, -1, 0))
    return np.searchsorted(CONFIG["rings"][1:-1], far, "right")


_pairs = jax.jit(
    lambda model, q, data: pairs(model, laws(model, q, data.size), data)[0],
    static_argnums=0,
)


def counted(model, q, quakes):
    """What came and what was expected: `fine` in cells [span, east, north], and of the children of the given quakes by direction and by distance. A quake counts as a child of each quake before it with the chance that it is."""
    n, edges = len(quakes.time), EDGES
    small = quakes.size < GIVEN
    points, law = clouds(model, q, quakes.size)
    until = np.asarray(
        come(model, law, jnp.maximum(SPANS[:, None] - quakes.time, 0.0))
    )
    children = np.asarray(law.children) * np.diff(until, axis=0)  # [span, quake]
    where = quakes.place[:, None] + points
    cell = [np.searchsorted(e, where[..., k], "right") - 1 for k, e in enumerate(edges)]
    shape = [len(e) - 1 for e in edges]
    good = (
        (cell[0] >= 0) & (cell[0] < shape[0]) & (cell[1] >= 0) & (cell[1] < shape[1])
    )
    flat = np.where(good, cell[0] * shape[1] + cell[1], 0)
    share = np.zeros((n, shape[0] * shape[1]))
    np.add.at(share, (np.arange(n)[:, None], flat), good / CONFIG["points"])
    even = np.full(share.shape[1], 1 / share.shape[1])
    expected = np.outer(np.diff(SPANS) * float(law.background), even) + children @ share
    seen = np.histogramdd(
        np.column_stack([quakes.time, quakes.place])[small], [SPANS, *edges]
    )[0]

    strong = np.flatnonzero(~small)
    data = filled(quakes, 0.0, DAYS)
    here = np.asarray(_pairs(model, jnp.asarray(q), data))[:n, :n]
    chance = here / (float(law.background) / AREA + here.sum(1, keepdims=True))
    chance = chance[small][:, strong]
    move = quakes.place[small][:, None] - quakes.place[strong]
    whole = children.sum(0)[strong, None] * good[strong] / CONFIG["points"]
    lines = {}
    for name, place, many in (
        ("sectors", sector, CONFIG["sectors"]),
        ("rings", ring, len(CONFIG["rings"]) - 1),
    ):
        lines[name] = (
            np.bincount(place(move).ravel(), chance.ravel(), many),
            np.bincount(place(points[strong]).ravel(), whole.ravel(), many),
        )
    return dict(fine=(seen, expected.reshape(seen.shape)), **lines)


def pooled(cells):
    """Fine cells [span, east, north] added up to coarse ones."""
    a, b = CONFIG["coarse"]
    t, x, y = cells.shape
    return cells.reshape(t, x // a, a, y // b, b).sum((2, 4))


def pearson(came, expected):
    """(N − Λ) / √Λ in each cell, for a rate that is never zero."""
    return (came - expected) / np.sqrt(expected)


def views(count):
    """The same quakes looked at in six ways: `(came, expected)` for each."""
    came, expected = count["fine"]
    coarse = pooled(came), pooled(expected)
    return dict(
        fine=(came.sum(0), expected.sum(0)),
        coarse=tuple(v.sum(0) for v in coarse),
        spans=tuple(v.sum((1, 2)) for v in coarse),
        both=coarse,
        sectors=count["sectors"],
        rings=count["rings"],
    )


def chi_squares(count):
    """Σ (N − Λ)² / Λ over the cells of each view."""
    return {k: float((pearson(*v) ** 2).sum()) for k, v in views(count).items()}


def made_year(model, q, beta, strong, rng):
    """A year from the model, with the given quakes as they came."""
    made = make(model, q, beta, strong, 0.0, DAYS, rng, largest=CONFIG["given"])
    both = Quakes(*(np.concatenate(v) for v in zip(strong, made, strict=True)))
    return both.those(np.argsort(both.time))


def beta_below(size):
    """β of Gutenberg and Richter for sizes that end at the given quakes, from their mean."""
    mean, top = size[size < GIVEN].mean(), GIVEN
    return brentq(lambda b: 1 / b - top / np.expm1(b * top) - mean, 1e-3, 50.0)

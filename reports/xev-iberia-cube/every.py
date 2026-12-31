"""A GEV at every cell, in one table: for each cell and each shape on a grid, the best location and scale, the curvature there, and the evidence.

Every choice of the shape (each cell its own, one for all, one for the neighbourhood) is then a choice of weights over the columns of the table. No fit runs again.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from network import CENTRE, REACH, Group, climb, law
from pyrox_xtreme.primitives import gev_log_prob, gev_log_survival

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
SHAPES = np.linspace(*CONFIG["shapes"][:2], CONFIG["shapes"][2])
OWN = -0.5 * (SHAPES / CONFIG["shape"]) ** 2  # the prior of a cell's own shape, up to a constant


class Table(NamedTuple):
    peak: np.ndarray  # (cell, shape, 2): log location and log(scale / location)
    root: np.ndarray  # (cell, shape, 2, 2): a root of their covariance
    evidence: np.ndarray  # (cell, shape): log p(record | shape), in nats


def allowed(y, shape):
    """A place to start from: a Gumbel around the mean, made wide enough that a law with this shape allows every value of the record."""
    width = jnp.nanstd(y) * jnp.sqrt(6.0) / jnp.pi
    first = jnp.nanmean(y) - jnp.euler_gamma * width
    far = jnp.where(shape < 0, jnp.nanmax(y) - first, first - jnp.nanmin(y))
    width = jnp.maximum(width, CONFIG["room"] * jnp.abs(shape) * far)
    return jnp.array([jnp.log(first), jnp.log(width / first), shape])


def given(y, shape):
    """The fit of one record with a shape that is given: Newton for the other two numbers."""
    known = Group(
        jnp.asarray(CENTRE).at[2].set(shape),
        jnp.asarray(REACH).at[2].set(CONFIG["known"]),
    )
    v, root, evidence = climb(y, known, allowed(y, shape))
    cov = (root @ root.T)[:2, :2]
    return v[:2], jnp.linalg.cholesky(cov), evidence


@jax.jit
def _some(y, shape):
    return jax.vmap(given)(y, shape)


def table(y):
    """Every record with every shape. `y` is (cell, year), nan where a year is hidden."""
    n, k = len(y), len(SHAPES)
    cell, shape = np.repeat(np.arange(n), k), np.tile(SHAPES, n)
    size, out = CONFIG["block"], []
    for i in range(0, n * k, size):
        # the last block is filled up, so that one size is compiled
        pick = np.arange(i, i + size) % (n * k)
        out.append([np.asarray(a) for a in _some(jnp.asarray(y[cell[pick]]), jnp.asarray(shape[pick]))])
    parts = [np.concatenate(a)[: n * k].reshape(n, k, *a[0].shape[1:]) for a in zip(*out, strict=True)]
    if not all(np.isfinite(p).all() for p in parts):
        raise ValueError("a fit has failed")
    return Table(*parts)


def weights(logs):
    """From nats to weights that sum to one over the shapes."""
    w = np.exp(logs - logs.max(-1, keepdims=True))
    return w / w.sum(-1, keepdims=True)


def middle_of(w):
    """The mean and the spread of the shape under some weights."""
    mean = w @ SHAPES
    return mean, np.sqrt(np.maximum(w @ SHAPES**2 - mean**2, 0))


def draw(fits, w, seed, many=CONFIG["draws"]):
    """Draws of the three numbers of each cell, (draw, cell, 3): a shape by its weight, then the other two from the fit with that shape. `w` is (cell, shape), or (shape,) if all cells share a shape in every draw."""
    rng, n = np.random.default_rng(seed), len(fits.peak)
    together = w.ndim == 1
    c = np.cumsum(w, -1)
    u = rng.random((many, 1 if together else n))
    pick = np.stack([np.searchsorted(row / row[-1], q) for row, q in zip(np.atleast_2d(c), u.T, strict=True)], 1)
    pick = np.broadcast_to(pick, (many, n))
    cell = np.arange(n)
    z = rng.standard_normal((many, n, 2))
    two = fits.peak[cell, pick] + np.einsum("rcij,rcj->rci", fits.root[cell, pick], z)
    return np.concatenate([two, SHAPES[pick][..., None]], -1)


@jax.jit
def score(v, y):
    """What the draws (draw, cell, 3) say about years they haven't seen, (cell, year): nats, and the chance of a higher value; nan where there is no year."""

    def one(v, y):
        there = jnp.isfinite(y)
        many = law(v[:, None])
        value = jnp.where(there, y, 1.0)
        nats = jax.nn.logsumexp(gev_log_prob(value, *many), 0) - jnp.log(len(v))
        chance = jnp.exp(gev_log_survival(value, *many)).mean(0)
        return jnp.where(there, nats, jnp.nan), jnp.where(there, chance, jnp.nan)

    return jax.lax.map(lambda q: one(*q), (v.swapaxes(0, 1), y), batch_size=32)

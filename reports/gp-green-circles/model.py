"""One GP for each pixel, all in one call: the index of plants over a year, from the days without a cloud.

y = f(day) + noise, f = level + Matérn(day), and the settings (size, length) come from a table: the evidence
of every pixel under every pair of settings. Its best column is what all pixels share, its best entries are what each
pixel has for itself, and the weights of the columns are the group.
The noise is known: two looks a few days apart in winter, when nothing grows, differ by about that much.
"""

from pathlib import Path

import gaussx_infer as gi
import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
from kernellib.functional import matern_kernel

from geobench.tutorials.settings import read_settings


jax.config.update("jax_enable_x64", True)
CONFIG = read_settings(__file__)
HERE = Path(__file__).parent
LEVEL, SPREAD = CONFIG["level"]["mean"], CONFIG["level"]["spread"]
NOISE = CONFIG["noise"]
SIZES, LENGTHS = (
    np.geomspace(*CONFIG[k][:2], CONFIG[k][2]) for k in ("sizes", "lengths")
)
GRID = np.log(
    np.stack(np.meshgrid(SIZES, LENGTHS, indexing="ij"), -1).reshape(-1, 2)
)  # (G, 2)


def looks():
    """The days of the scenes, (T,), and the index of each pixel, (P, T), nan under a cloud."""
    with np.load(HERE / "data/fields.npz") as file:
        return file["day"].astype(float), file["index"].astype(float).reshape(
            len(file["day"]), -1
        ).T


def pack(day, index):
    """The clear looks of each pixel at the front of its row: days, values and 1 for a look, (P, N) each."""
    clear = np.isfinite(index)
    order = np.argsort(~clear, 1, kind="stable")[:, : clear.sum(1).max()]
    there = np.take_along_axis(clear, order, 1)
    return (
        day[order],
        np.where(there, np.take_along_axis(index, order, 1), LEVEL),
        there.astype(float),
    )


def kernel(s, t, theta):
    size, length = jnp.exp(theta[0]), jnp.exp(theta[1])
    return SPREAD**2 + matern_kernel(
        s[:, None], t[:, None], size**2, length, CONFIG["smoothness"]
    )


def covariance(day, there, theta):
    """Of the looks. An empty slot has the variance one and no link to the others."""
    return kernel(day, day, theta) * there * there[:, None] + jnp.diag(
        jnp.where(there > 0, NOISE**2, 1.0)
    )


def evidence(theta, day, y, there):
    """log p(y) of one pixel. An empty slot holds the mean, and its constant is taken off."""
    K = lx.MatrixLinearOperator(
        covariance(day, there, theta), lx.positive_semidefinite_tag
    )
    return (
        gi.gaussian_log_prob(jnp.zeros(len(y)), K, y - LEVEL)
        + 0.5 * jnp.log(2 * jnp.pi) * (1 - there).sum()
    )


def predict(theta, day, y, there, at):
    """Mean and variance of f on the days `at`, for one pixel."""
    L = jnp.linalg.cholesky(covariance(day, there, theta))
    across = kernel(day, at, theta) * there[:, None]
    half = jax.scipy.linalg.solve_triangular(L, across, lower=True)
    white = jax.scipy.linalg.solve_triangular(L, y - LEVEL, lower=True)
    return LEVEL + half.T @ white, SPREAD**2 + jnp.exp(2 * theta[0]) - (half**2).sum(0)


_evidence_table = jax.jit(
    jax.vmap(jax.vmap(evidence, (0, None, None, None)), (None, 0, 0, 0))
)


def evidence_table(looks, batch):
    """log p(y) of each pixel under each pair of settings, (P, G)."""
    return np.concatenate(
        [
            np.asarray(_evidence_table(GRID, *(a[i : i + batch] for a in looks)))
            for i in range(0, len(looks[0]), batch)
        ]
    )


def group(table):
    """The share of the pixels that has each pair of settings, (G,), and what this says about each pixel, (P, G).

    Expectation maximisation: the share is the mean of the pixels' weights, and those are share × evidence.
    """
    likely = np.exp(table - table.max(1, keepdims=True))
    share = np.full(len(GRID), 1 / len(GRID))
    for _ in range(CONFIG["rounds"]):
        weight = share * likely
        weight /= weight.sum(1, keepdims=True)
        share = weight.mean(0)
    return share, weight

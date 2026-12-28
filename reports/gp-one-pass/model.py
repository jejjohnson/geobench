"""The passes, and the exact posterior of three settings on a grid: no sampler is needed for that."""

from pathlib import Path

import numpy as np

from geobench.tutorials.kernels import matern
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


HERE = Path(__file__).parent
# we fit the first stretch, and hide the second one
SOUTH, NORTH, BEYOND = CONFIG["south"], CONFIG["north"], CONFIG["beyond"]
# cm, km, cm
SIZE, WIDTH, NOISE = (np.geomspace(*CONFIG[k]) for k in ("size", "width", "noise"))
MEAN = CONFIG["mean"]  # cm, the prior spread of the mean
PRIORS = CONFIG["priors"]  # (median, spread of the logarithm)
FITTED, HIDDEN = CONFIG["fitted"], CONFIG["hidden"]  # readings that a visit needs


def passes():
    """Every visit as (cycle, km, height, number of readings that we fit). The rest is north of them, and hidden."""
    z = np.load(HERE / "data/passes.npz")
    out = []
    for cycle in np.unique(z["cycle"]):
        k = (
            (z["cycle"] == cycle)
            & (z["lat"] > SOUTH)
            & (z["lat"] < BEYOND)
            & np.isfinite(z["height"])
        )
        lat, lon = (
            np.radians(z["lat"][k].astype(float)),
            np.radians(z["lon"][k].astype(float)),
        )
        order = np.argsort(lat)
        lat, lon, y = lat[order], lon[order], z["height"][k].astype(float)[order]
        step = 6371 * np.hypot(np.diff(lat), np.diff(lon) * np.cos(lat[1:]))
        n = int((lat < np.radians(NORTH)).sum())
        if n >= FITTED and len(y) - n >= HIDDEN:
            out.append((int(cycle), np.concatenate([[0], np.cumsum(step)]), y, n))
    return out


def scores(x, y):
    """log p(y | size, width, noise) on the grid, with the mean integrated out. One eigenproblem for each width."""
    out = np.empty((len(SIZE), len(WIDTH), len(NOISE)))
    for j, width in enumerate(WIDTH):
        w, V = np.linalg.eigh(matern(abs(x[:, None] - x), width))
        v = np.maximum(w, 0) * SIZE[:, None, None] ** 2 + NOISE[:, None] ** 2
        c, o = V.T @ y, V.T @ np.ones(len(x))
        yy, oy, oo = (c**2 / v).sum(-1), (c * o / v).sum(-1), (o**2 / v).sum(-1)
        out[:, j] = -0.5 * (
            np.log(2 * np.pi * v).sum(-1)
            + yy
            - oy**2 / (oo + MEAN**-2)
            + np.log(1 + MEAN**2 * oo)
        )
    return out


def belief(prior):
    """The log prior on the grid. The grid is even in the logarithms, so this is a density there."""
    parts = [
        -0.5 * (np.log(at / prior[k][0]) / prior[k][1]) ** 2
        for k, at in (("size", SIZE), ("width", WIDTH), ("noise", NOISE))
    ]
    return parts[0][:, None, None] + parts[1][:, None] + parts[2]


def share(log):
    p = np.exp(log - log.max())
    return p / p.sum()


def quantiles(p, at, q=(0.05, 0.5, 0.95)):
    """Of one setting, from its probabilities on an even logarithmic grid."""
    below = np.cumsum(p) - 0.5 * p
    return np.exp(np.interp(q, below, np.log(at)))


def predict(x, y, new, size, width, noise):
    """Mean and variance of a new reading, with the mean of the sea integrated out."""
    K = (
        size**2 * matern(abs(x[:, None] - x), width)
        + MEAN**2
        + noise**2 * np.eye(len(x))
    )
    k = size**2 * matern(abs(new[:, None] - x), width) + MEAN**2
    A = np.linalg.solve(K, np.column_stack([y, k.T]))
    return k @ A[:, 0], size**2 + MEAN**2 + noise**2 - (k * A[:, 1:].T).sum(1)

"""Ways to choose the length of a kernel: rules that look at the places, and scores that look at the readings. Distances are in 1,000 km."""

import sys
from pathlib import Path

import numpy as np

from geobench.tutorials.settings import read_settings


HERE = Path(__file__).parent
sys.path[1:1] = [
    str(HERE.parent / "kern-ocean-patterns"),
    str(HERE.parent / "kern-world-map"),
]
from globe import area, december, of_distance, on_globe  # noqa: E402
from patterns import NOISE, readings  # noqa: E402


CONFIG = read_settings(__file__)


NAMES = ("rbf", "matern32", "matern12")
ATLANTIC = CONFIG["atlantic"]  # latitude and longitude of the busy corner


def points(places, stretch=1.0):
    """The places in space. With a stretch above one, the way along the axis of the Earth counts more: a shorter reach from north to south."""
    return on_globe(places) * np.array([1, 1, stretch])


def between(a, b):
    return np.sqrt(np.maximum(0, (a**2).sum(1)[:, None] + (b**2).sum(1) - 2 * a @ b.T))


def crowded(year, n=1000, share=0.9):
    """Readings in 90 % of the cells of the North Atlantic, about 600, and the others anywhere else."""
    places, warmer = december(year)
    south, north, west, east = ATLANTIC
    busy = (
        (places[:, 0] >= south)
        & (places[:, 0] <= north)
        & (places[:, 1] >= west)
        & (places[:, 1] <= east)
    )
    rng, w = np.random.default_rng(year), area(places)
    many = int(share * busy.sum())
    first = rng.choice(np.flatnonzero(busy), many, replace=False)
    rest = rng.choice(
        np.flatnonzero(~busy), n - many, replace=False, p=w[~busy] / w[~busy].sum()
    )
    seen = np.r_[first, rest]
    return places, warmer, seen, warmer[seen] + NOISE * rng.normal(size=n)


def rules(X):
    """Lengths from the places alone."""
    d, n = between(X, X), len(X)
    spread, near = X.std(0, ddof=1).mean(), np.sort(d, 1)
    # neighbour k of each place, where the place itself is number 0
    return dict(
        median=np.median(d[np.triu_indices(n, 1)]),
        mean=np.mean(d[np.triu_indices(n, 1)]),
        near5=np.median(near[:, max(1, int(0.05 * n))]),
        near1=np.median(near[:, max(1, int(0.01 * n))]),
        silverman=spread * (n * 5 / 4) ** (-1 / 7),
        scott=spread * n ** (-1 / 7),
    )


def scores(K, y):
    """Alignment with the readings, and the error when each reading is left out in turn. The size comes from the variance of the readings."""
    z, n = y - y.mean(), len(y)
    size2 = max(z.var() - NOISE**2, 0.05)
    M = np.linalg.inv(size2 * K + NOISE**2 * np.eye(n))
    alpha = M @ z
    centred = K - K.mean(0) - K.mean(1)[:, None] + K.mean()
    like = lambda A: float(z @ A @ z / np.linalg.norm(A) / (z @ z))
    return dict(
        align=like(K),
        centred=like(centred),
        left_out=float(np.sqrt(np.mean((alpha / np.diag(M)) ** 2))),
    ), size2 * alpha


def off(guess, truth, w):
    return float(np.sqrt((w * (guess - truth) ** 2).sum()))

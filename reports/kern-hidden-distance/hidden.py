"""From a kernel to its distance, and from a distance to coordinates."""

import sys
from pathlib import Path

import numpy as np


HERE = Path(__file__).parent
sys.path.insert(1, str(HERE.parent / "kern-two-oceans"))
from oceans import maps  # noqa: E402


def departures():
    """Places, their ocean (0 Pacific, 1 Caribbean), how much warmer than normal they were on each date
    (dates x places), in units of the usual departure of the place, and this usual departure in °C."""
    with np.load(HERE / "data/twenty.npz") as d:
        sea, latitude, longitude = d["sea"].astype(float), d["latitude"], d["longitude"]
    wet = np.isfinite(sea).all((0, 1))
    j, i = np.nonzero(wet)
    places = np.c_[longitude[i], latitude[j]]
    cells, _, ocean, _ = maps()
    ocean = ocean[[int(np.flatnonzero((cells == p).all(1))[0]) for p in places]]
    warmer = (sea - sea.mean(0))[:, :, wet].reshape(-1, len(places))
    size = np.sqrt((warmer**2).mean(0))
    return places, ocean, warmer / size, size


def squared(K):
    """The squared distance hidden in a kernel matrix: k(x, x) + k(x', x') - 2 k(x, x')."""
    size = np.diag(K)
    return size[:, None] + size[None] - 2 * K


def coordinates(D2):
    """Classical scaling: eigenvalues (largest first) of the centred matrix, and coordinates for the positive ones."""
    middle = np.eye(len(D2)) - 1 / len(D2)
    values, vectors = np.linalg.eigh(-0.5 * middle @ D2 @ middle)
    values, vectors = values[::-1], vectors[:, ::-1]
    return values, vectors[:, values > 0] * np.sqrt(values[values > 0])


def straight(X):
    return np.sqrt(np.maximum(((X[:, None] - X[None]) ** 2).sum(-1), 0))


def turned(X, onto, stretch=True):
    """`X`, moved, turned, mirrored and (with `stretch`) scaled so that it lies as close to `onto` as possible (Procrustes)."""
    A, B = X - X.mean(0), onto - onto.mean(0)
    U, s, V = np.linalg.svd(A.T @ B)
    return A @ U @ V * (s.sum() / (A**2).sum() if stretch else 1.0) + onto.mean(0)

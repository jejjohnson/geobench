"""The readings, four ways to compute a distance, and a guess from the nearest neighbours."""

import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from geobench.tutorials.globe import on_globe
from geobench.tutorials.kernels import matern


HERE = Path(__file__).parent
sys.path.insert(1, str(HERE.parent / "kern-two-oceans"))
from oceans import EARTH  # noqa: E402


def readings():
    """Longitude and latitude, the same places in space (km from the centre of the Earth), sea level (cm), satellite, time (days)."""
    with np.load(HERE / "data/tracks.npz") as d:
        places = np.c_[d["longitude"], d["latitude"]]
        return (
            places,
            in_space(places),
            d["level"].astype(float),
            d["satellite"],
            d["time"],
        )


def in_space(places):
    lon, lat = places.T
    return on_globe(lat, lon, EARTH)


# Distances between a[n] and b[n], in the number format of `a`. Each is exact on paper.
def expanded(a, b):
    """‖a‖² + ‖b‖² − 2a·b, what a fast library does, since a·b is one matrix product."""
    return np.sqrt(
        np.maximum((a * a).sum(-1) + (b * b).sum(-1) - 2 * (a * b).sum(-1), 0)
    )


def subtracted(a, b):
    return np.sqrt(((a - b) ** 2).sum(-1))


def by_angle(a, b):
    """Along the surface, from the angle between the two."""
    r = a.dtype.type(EARTH)
    return r * np.arccos(np.clip((a / r * (b / r)).sum(-1), -1, 1))


def neighbours(X, new, k):
    """The k nearest rows of X for each row of `new`: distances and positions, with a tree."""
    d, i = cKDTree(X).query(new, k, workers=-1)
    return d.reshape(len(new), k), i.reshape(len(new), k)


def in_batches(X, new, k, rows=1024):
    """The same without a tree: all distances, a few rows at a time."""
    size, found = (X**2).sum(1), []
    for a in range(0, len(new), rows):
        some = new[a : a + rows]
        d2 = (some**2).sum(1)[:, None] + size - 2 * some @ X.T
        i = np.argpartition(d2, k, axis=1)[:, :k]
        found.append(
            np.take_along_axis(i, np.argsort(np.take_along_axis(d2, i, 1), 1), 1)
        )
    return np.concatenate(found)


def guess(X, y, new, k, length, noise, rows=500):
    """Gaussian process with a Matérn 3/2 and only the k nearest readings, mean zero, size one."""
    d, i = neighbours(X, new, k)
    out = []
    for a in range(0, len(new), rows):
        q = i[a : a + rows]
        K = matern(
            subtracted(X[q][:, :, None], X[q][:, None]), length
        ) + noise * np.eye(k)
        out.append(
            (
                np.linalg.solve(K, matern(d[a : a + rows], length)[..., None])[..., 0]
                * y[q]
            ).sum(1)
        )
    return np.concatenate(out)

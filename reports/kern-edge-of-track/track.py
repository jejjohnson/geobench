"""What the pages of chapter 8 share: the looks of the satellite, and how strongly two variables depend on each other."""

from pathlib import Path

import numpy as np

from geobench.tutorials.kernels import rbf, squared_distances
from geobench.tutorials.settings import read_settings


HERE = Path(__file__).parent
CONFIG = read_settings(__file__)
EDGE = 95 / 2  # beams from the middle of the track to its edge
STEP = CONFIG["step"]  # degrees between two beams


def looks():
    """Every kept look: `heat` (N, 22) in K, `water` in mm, `angle` from −1 to 1 across the track, and `passage`."""
    with np.load(HERE / "data/track.npz") as d:
        return dict(
            heat=d["heat"] / 100.0,
            water=d["water"].astype(float),
            angle=(d["beam"] - EDGE) / EDGE,
            passage=d["passage"].astype(int),
        )


def centred(K):
    """H K H: every row and every column gets the mean zero."""
    return K - K.mean(0) - K.mean(1, keepdims=True) + K.mean()


def table(x, length):
    """The kernel between all pairs of numbers: an RBF of this length, or the `line` or the `distance` kernel."""
    x = np.asarray(x, float).reshape(len(x), -1)
    if length == "line":
        return x @ x.T
    if length == "distance":
        return -np.sqrt(squared_distances(x, x)) / 2
    return rbf(x, x, length)


def hsic(first, second):
    """The dependence between two variables, from their kernel tables."""
    return float((centred(first) * centred(second)).mean())


def cka(first, second):
    """The same between 0 and 1."""
    return hsic(first, second) / np.sqrt(hsic(first, first) * hsic(second, second))


def standard(x):
    return (x - x.mean()) / x.std()


def by_angle(values, angle, bins=10):
    """The mean and the spread of some values in equal pieces of the track."""
    assert np.abs(angle).max() <= 1, "the angle from −1 to 1, not standardised"
    piece = np.clip(((angle + 1) / 2 * bins).astype(int), 0, bins - 1)
    parts = [values[piece == j] for j in range(bins)]
    return np.array([p.mean() for p in parts]), np.array([p.std() for p in parts])

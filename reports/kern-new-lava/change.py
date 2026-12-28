"""Which change is unusual? Scores for a pair of pixels, before and after, by a difference, a prediction, and the pair as a whole."""

from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from geobench.tutorials.kernels import rbf, solve_ridge
from geobench.tutorials.settings import read_settings


HERE = Path(__file__).parent
CONFIG = read_settings(__file__)
FLOOR, LENGTHS, RIDGES = CONFIG["floor"], CONFIG["lengths"], CONFIG["ridges"]


def island():
    """The two images as the root of the reflectance, (H, W, bands), and where the land and the new lava are."""
    with np.load(HERE / "data/island.npz") as d:
        return (
            np.sqrt(d["before"].astype(float)),
            np.sqrt(d["after"].astype(float)),
            d["land"],
            d["lava"],
        )


def shuffled(rows):
    """The rows in another order in which none keeps its place: each before gets the after of another pixel."""
    return np.roll(rows, len(rows) // 2, axis=0)


def whiten(old, new):
    """`new` with mean 0, and with variance 1 in each direction of `old` that isn't much smaller than the others."""
    mean, sd = old.mean(0), old.std(0)
    e, V = np.linalg.eigh(np.atleast_2d(np.cov(((old - mean) / sd).T)))
    return ((new - mean) / sd) @ V / np.sqrt(e + FLOOR)


def spread(old, new):
    """The squared distance to the mean of `old`, in its standard deviations (Mahalanobis)."""
    e = new - old.mean(0)
    return (e @ np.linalg.inv(np.atleast_2d(np.cov(old.T))) * e).sum(1)


def unexplained(K, k, ridge):
    """ξ(x) = k(x, x) − k_xᵀ (K + c I)⁻¹ k_x."""
    return 1 - (k * solve_ridge(K, k.T, ridge).T).sum(1)


def simple(x, y, X, Y):
    """Scores without a kernel, of pairs X, Y, learned from x, y. A larger number is more unusual."""
    line = lambda a, b, A, B: spread(
        *(
            v
            - np.c_[u, np.ones(len(u))]
            @ np.linalg.lstsq(np.c_[a, np.ones(len(a))], b, rcond=None)[0]
            for u, v in ((a, b), (A, B))
        )
    )
    scale = lambda a, A: (A - a.mean(0)) / a.std(0)
    return {
        "after alone": spread(y, Y),
        "difference": ((scale(y, Y) - scale(x, X)) ** 2).sum(1),
        "line": line(x, y, X, Y),
        "line back": line(y, x, Y, X),
        "normal pair": spread(np.c_[x, y], np.c_[X, Y]) - spread(x, X) - spread(y, Y),
    }


def predicted(x, y, X, Y, length, ridge):
    """How far Y is from its prediction from X by kernel ridge."""
    a, A = whiten(x, x), whiten(x, X)
    mean, K = y.mean(0), rbf(a, a, length)
    weights = solve_ridge(K, y - mean, ridge)
    return spread(y - mean - K @ weights, Y - mean - rbf(A, a, length) @ weights)


def pair_score(x, y, X, Y, length, ridge):
    """ξ(x, y) − ξ(x) − ξ(y), with the product of the two kernels for the pair."""
    tables = [
        (rbf(a, a, length), rbf(A, a, length))
        for a, A in ((whiten(x, x), whiten(x, X)), (whiten(y, y), whiten(y, Y)))
    ]
    (Kx, kx), (Ky, ky) = tables
    return (
        unexplained(Kx * Ky, kx * ky, ridge)
        - unexplained(Kx, kx, ridge)
        - unexplained(Ky, ky, ridge)
    )


def real_or_shuffled(x, y, X, Y, length, ridge):
    """Kernel ridge on +1 for shuffled pairs and −1 for real ones."""
    real, false = np.c_[x, y], np.c_[x, shuffled(y)]
    A = whiten(real, np.r_[real, false])
    weights = solve_ridge(
        rbf(A, A, length), np.r_[-np.ones(len(x)), np.ones(len(x))], ridge
    )
    return rbf(whiten(real, np.c_[X, Y]), A, length) @ weights


KERNEL = {
    "prediction": predicted,
    "pair score": pair_score,
    "real or shuffled": real_or_shuffled,
}


def ranked(score, bad):
    """The chance that a bad pair gets a higher score than a good one (the area under the curve)."""
    place, many = rankdata(score) - 1, bad.sum()
    return float((place[bad].mean() - (many - 1) / 2) / (len(score) - many))


def choose(method, x, y, X, Y):
    """The length and the ridge that tell held-out real pairs X, Y best from shuffled ones. Needs no known change."""
    both = np.r_[X, X], np.r_[Y, shuffled(Y)]
    bad = np.arange(2 * len(X)) >= len(X)
    tried = {
        (length, ridge): ranked(method(x, y, *both, length, ridge), bad)
        for length in LENGTHS
        for ridge in RIDGES
    }
    return max(tried, key=tried.get)

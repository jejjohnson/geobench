"""Kernel ridge regression and its two dials, on the pixels of `../kern-split-window`."""

import sys
from pathlib import Path

import numpy as np

from geobench.tutorials.kernels import kernel_ridge, rbf
from geobench.tutorials.runs import rms
from geobench.tutorials.settings import read_settings


HERE = Path(__file__).parent
sys.path.insert(1, str(HERE.parent / "kern-split-window"))
from model import pixels  # noqa: E402, F401


CONFIG = read_settings(__file__)


def drawn(d, many, seed=CONFIG["seed"]):
    """True for `many` pixels drawn at random."""
    i = np.zeros(len(d["y"]), bool)
    i[np.random.default_rng(seed).permutation(len(i))[:many]] = True
    return i


def some(d, many, seed=CONFIG["seed_some"]):
    """`many` pixels drawn at random, still in the order of time."""
    i = drawn(d, many, seed)
    return {k: d[k][i] for k in ("X", "y", "day", "slant")}


def guess(d, old, new, kernel, ridge):
    """The guess for the rows `new` from the rows `old`; the scale and the mean come from `old`."""
    return kernel_ridge(d["X"][old], d["y"][old], d["X"][new], kernel, ridge)


def left_days(d, kernel, ridge, known=None):
    """Each day from the other days. Only the rows in `known` are learned from, but all rows are guessed."""
    out, known = (
        np.empty(len(d["y"])),
        np.ones(len(d["y"]), bool) if known is None else known,
    )
    for t in np.unique(d["day"]):
        out[d["day"] == t] = guess(
            d, known & (d["day"] != t), d["day"] == t, kernel, ridge
        )
    return out


def line(A, B):
    return 100 * (
        1 + A @ B.T
    )  # weights with a standard deviation of 10 °C: nearly free


def bell(length):
    return lambda A, B: rbf(A, B, length)


def both(length):
    return lambda A, B: line(A, B) + rbf(A, B, length)


def on_itself(K, y, ridges):
    """For each ridge: the error on the pixels it has seen, the leave-one-out error, and how many numbers are free in the kernel part (the mean is one more, not counted). One eigendecomposition for all.

    The model is the one of `guess`: it takes out the mean of the rows that it learns from, so without row n it is the mean of the others.
    """
    n = len(y)
    values, U = np.linalg.eigh(K)
    values, others = np.maximum(values, 0), (y.sum() - y) / (n - 1)
    out = []
    for c in ridges:
        solved = U @ (
            (U.T @ np.c_[y, np.ones(n)]) / (values + c)[:, None]
        )  # of the targets, and of a column of ones
        inverse = (U**2 / (values + c)).sum(1)  # the diagonal
        seen, one_out = (
            c * (solved[:, 0] - y.mean() * solved[:, 1]),
            (solved[:, 0] - others * solved[:, 1]) / inverse,
        )
        out.append((rms(seen), rms(one_out), float((values / (values + c)).sum())))
    return np.array(out), values[::-1]

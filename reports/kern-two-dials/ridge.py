"""Kernel ridge regression and its two dials, on the pixels of `../kern-split-window`."""

import sys
from pathlib import Path

import numpy as np


HERE = Path(__file__).parent
sys.path.insert(1, str(HERE.parent / "kern-split-window"))
from model import pixels, rbf, rms, solve  # noqa: E402, F401


def drawn(d, many, seed=0):
    """True for `many` pixels drawn at random."""
    i = np.zeros(len(d["y"]), bool)
    i[np.random.default_rng(seed).permutation(len(i))[:many]] = True
    return i


def some(d, many, seed=0):
    """`many` pixels drawn at random, still in the order of time."""
    i = drawn(d, many, seed)
    return {k: d[k][i] for k in ("X", "y", "day", "slant")}


def scaled(old, new):
    m, s = old.mean(0), old.std(0)
    return (old - m) / s, (new - m) / s


def guess(d, old, new, kernel, ridge):
    """The guess for the rows `new` from the rows `old`; the scale and the mean come from `old`."""
    A, B = scaled(d["X"][old], d["X"][new])
    mean = d["y"][old].mean()
    return mean + kernel(B, A) @ solve(kernel(A, A), d["y"][old] - mean, ridge)


def left_days(d, kernel, ridge, known=None):
    """Each day from the other days. Only the rows in `known` are learned from, but all rows are guessed."""
    out, known = np.empty(len(d["y"])), np.ones(len(d["y"]), bool) if known is None else known
    for t in np.unique(d["day"]):
        out[d["day"] == t] = guess(d, known & (d["day"] != t), d["day"] == t, kernel, ridge)
    return out


def line(A, B):
    return 100 * (1 + A @ B.T)  # weights with a standard deviation of 10 °C: nearly free


def bell(length):
    return lambda A, B: rbf(A, B, length)


def both(length):
    return lambda A, B: line(A, B) + rbf(A, B, length)


def on_itself(K, z, ridges):
    """For each ridge: the error on the pixels it has seen, the leave-one-out error, and how many numbers are free. One eigendecomposition for all."""
    n = len(z)
    middle = np.eye(n) - 1 / n
    values, U = np.linalg.eigh(middle @ K @ middle)
    values, q = np.maximum(values, 0), U.T @ (z - z.mean())
    out = []
    for c in ridges:
        rest = c / (values + c)
        left = U @ (rest * q)
        out.append((rms(left), rms(left / ((U**2 * rest).sum(1) - 1 / n)), float((values / (values + c)).sum())))
    return np.array(out), values[::-1], q[::-1]

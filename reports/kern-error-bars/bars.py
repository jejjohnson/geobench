"""A Gaussian process on the pixels of `../kern-split-window`: the fit of `../kern-two-dials` with an error bar and a score."""

import sys
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from geobench.tutorials.kernels import standardise


HERE = Path(__file__).parent
sys.path.insert(1, str(HERE.parent / "kern-two-dials"))
from ridge import bell, both, drawn, line, pixels, some  # noqa: E402, F401


def process(A, z, B, kernel, c, size=None):
    """The guess for the rows `B`, the variance of what we don't know, the size of the kernel, and the log evidence.

    `c` is the variance of the noise divided by the variance `size` of the kernel. If `size` is not given, it is the one with the most evidence.
    """
    n = len(z)
    L = cho_factor(kernel(A, A) + c * np.eye(n), lower=True)
    alpha = cho_solve(L, z)
    size = z @ alpha / n if size is None else size
    k = kernel(B, A)
    unknown = size * (
        np.array([kernel(b[None], b[None])[0, 0] for b in B])
        - (k * cho_solve(L, k.T).T).sum(1)
    )
    evidence = (
        -0.5 * (z @ alpha / size + n * np.log(2 * np.pi * size))
        - np.log(np.diag(L[0])).sum()
    )
    return k @ alpha, np.maximum(unknown, 0), size, evidence


def guess(d, old, new, kernel, c):
    """Mean, variance of the unknown and variance of the noise for the rows `new`, learned from the rows `old`."""
    A, B = standardise(d["X"][old], d["X"][new])
    mean = d["y"][old].mean()
    f, unknown, size, _ = process(A, d["y"][old] - mean, B, kernel, c)
    return mean + f, unknown, c * size


def left_days(d, kernel, c):
    out = np.empty((3, len(d["y"])))
    for t in np.unique(d["day"]):
        f, unknown, noise = guess(d, d["day"] != t, d["day"] == t, kernel, c)
        out[:, d["day"] == t] = f, unknown, np.full(len(f), noise)
    return out


def evidences(K, z, ridges):
    """The two parts of the log evidence for each ridge with the best size, and that size. One eigendecomposition for all."""
    n = len(z)
    values, U = np.linalg.eigh(K)
    values, q = np.maximum(values, 0), U.T @ z
    out = []
    for c in ridges:
        size = np.mean(q**2 / (values + c))
        out.append(
            (
                -0.5 * n * np.log(2 * np.pi * size)
                - 0.5 * n
                - 0.5 * np.log(values + c).sum(),
                size,
                0.5 * np.log1p(values / c).sum(),
            )
        )
    return np.array(out)

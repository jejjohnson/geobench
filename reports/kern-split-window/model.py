"""A linear model of the sea temperature, bent in two ways: with new columns, or with another dot product."""

from itertools import combinations_with_replacement
from math import factorial, prod
from pathlib import Path

import numpy as np

from geobench.tutorials.kernels import solve_ridge


HERE = Path(__file__).parent
NAMES = "at 11.2 µm", "11.2 less 12.3 µm", "11.2 less 8.4 µm", "slant"


def pixels():
    """The pixels that count: a good drifter, no cloud in the 3 x 3 pixels for the mask and for the agency, and one temperature in all nine.

    The four columns are the temperature at 11.2 micrometres, how much warmer it is than the ones at 12.3 and at 8.4, all in °C,
    and how slanted the satellite looks at the pixel, in degrees (0 is straight down).
    """
    with np.load(HERE / "data/pairs.npz") as d:
        P, good = (
            d["pixels"].astype(float),
            (d["quality"] == 0) & (d["flag"] == 5) & (d["error"] < 0.3),
        )
        same = np.ptp(np.nan_to_num(P[:, :, 3], nan=-1e3), axis=1) < 1
        q = good & (P[:, :, 5] == 0).all(1) & same & np.isfinite(P[:, 4]).all(1)
        _, short, middle, eleven, twelve = P[q, 4, :5].T
        X = np.c_[eleven, eleven - twelve, eleven - short, d["slant"][q]]
        day = np.unique(d["time"][q] // 86400, return_inverse=True)[1]
        return dict(
            X=X,
            y=d["sea"][q],
            day=day,
            slant=d["slant"][q],
            agency=d["product"][q],
            drifter=d["drifter"][q],
            time=d["time"][q],
            used=q,
        )


def powers(size, degree):
    """Every product of up to `degree` columns, as the list of the columns in it."""
    return [
        c
        for p in range(degree + 1)
        for c in combinations_with_replacement(range(size), p)
    ]


def columns(Z, degree):
    """The products as columns, each times a number, so that the dot product of two rows is (1 + z·z')^degree."""
    out = []
    for c in powers(Z.shape[1], degree):
        times = [c.count(j) for j in range(Z.shape[1])]
        out.append(
            np.sqrt(factorial(degree) / prod(map(factorial, [degree - len(c), *times])))
            * Z[:, list(c)].prod(1)
        )
    return np.stack(out, 1)


def polynomial(A, B, degree):
    return (1 + A @ B.T) ** degree


def waves(Z, W):
    """Random waves: the dot product of two rows is close to the RBF if W is drawn from a normal with 1 / length."""
    return np.c_[np.cos(Z @ W.T), np.sin(Z @ W.T)] / np.sqrt(len(W))


def with_columns(ridge, make):
    def fit(A, z, new):
        F = make(A)
        return make(new) @ solve_ridge(F.T @ F, F.T @ z, ridge)

    return fit


def with_kernel(ridge, k):
    return lambda A, z, new: k(new, A) @ solve_ridge(k(A, A), z, ridge)


def tree(A, z, new, fewest=10):
    """A regression tree: cut one column where it helps most, until fewer than `fewest` rows would be on one side."""
    out = np.empty(len(new))

    def grow(rows, there):
        if not len(there):
            return
        best, n = (0.0, None, None), len(rows)
        if n >= 2 * fewest:
            for j in range(A.shape[1]):
                order = rows[np.argsort(A[rows, j], kind="stable")]
                v, left = A[order, j], np.cumsum(z[order])
                k = np.arange(1, n)
                gain = (
                    left[:-1] ** 2 / k
                    + (left[-1] - left[:-1]) ** 2 / (n - k)
                    - left[-1] ** 2 / n
                )
                gain[(k < fewest) | (n - k < fewest) | (v[1:] == v[:-1])] = -np.inf
                i = int(gain.argmax())
                if gain[i] > best[0] + 1e-9:
                    best = float(gain[i]), j, (v[i] + v[i + 1]) / 2
        if best[1] is None:
            out[there] = z[rows].mean()
            return
        _, j, cut = best
        grow(rows[A[rows, j] <= cut], there[new[there, j] <= cut])
        grow(rows[A[rows, j] > cut], there[new[there, j] > cut])

    grow(np.arange(len(A)), np.arange(len(new)))
    return out


def left_days(d, fit, turn=None, days=None):
    """The guess for each day from the other days. The scale and the mean come from the other days too. `turn` rotates the scaled columns, and `days` guesses only these days."""
    guess = np.empty(len(d["y"]))
    for day in np.unique(d["day"]) if days is None else days:
        old, new = d["day"] != day, d["day"] == day
        m, s, mean = d["X"][old].mean(0), d["X"][old].std(0), d["y"][old].mean()
        A, B = (d["X"][old] - m) / s, (d["X"][new] - m) / s
        if turn is not None:
            A, B = A @ turn, B @ turn
        guess[new] = mean + fit(A, d["y"][old] - mean, B)
    return guess

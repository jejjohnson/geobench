"""A wave map from satellite tracks, solved to the end or stopped early.

The height of the waves at a place and time is a mean plus a Gaussian field with the Matérn-3/2 kernel

    k(r) = σ_f² (1 + √3 r) exp(−√3 r),    r² = d² / ℓ² + (t − t')² / τ²,

d the straight distance between two places on the globe in km and t in hours, and each reading has its own noise σ_ε.
A = K + σ_ε² I is the covariance of the readings. A stopped solve knows A⁻¹ only as C = S Sᵀ, with Sᵀ A S = I
(Wenger et al., 2022); the variance with C in place of A⁻¹ counts the missing work. gaussx's `partial_inverse` is the
same recursion.
Heights are divided by their mean of the day, so size and noise are shares of it; the reach ℓ is in km, the
memory τ in hours.
"""

import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular

from geobench.tutorials.globe import on_globe
from geobench.tutorials.kernels import squared_distances


HERE = Path(__file__).resolve().parent
EARTH = 6371.0  # km
STORM = "2023-11-02"  # the day of the page


def readings(day):
    """The readings of one day: (N, 4) with hour, latitude, longitude, height, and the number of the satellite, (N,)."""
    with np.load(HERE / "data/waves.npz") as data:
        mine = data["day"] == list(data["days"]).index(day)
        rows = np.stack(
            [
                data[name][mine].astype(float)
                for name in ("hour", "lat", "lon", "height")
            ],
            axis=1,
        )
        return rows, data["satellite"][mine]


def days(date):
    """The days on this date of the month: the 16th to fit, the 2nd to test."""
    with np.load(HERE / "data/waves.npz") as data:
        return [str(day) for day in data["days"] if day.endswith(f"-{date:02d}")]


def settings():
    return json.loads((HERE / "fits/settings.json").read_text())["settings"]


def scaled(theta, where):
    """(hour, latitude, longitude) as (t / τ, x / ℓ), x the place on the globe in km."""
    hour, place = where[:, 0], on_globe(where[:, 1], where[:, 2])
    return np.concatenate(
        [hour[:, None] / theta["memory"], EARTH / theta["reach"] * place], axis=1
    )


def kernel(theta, a, b):
    """The kernel between two sets of scaled places, 500 rows at a time and one thread for each piece."""

    def piece(first):
        r = np.sqrt(3 * squared_distances(a[first : first + 500], b))
        fall = np.exp(-r)
        r += 1
        r *= fall
        r *= theta["size"] ** 2
        K[first : first + 500] = r

    K = np.empty((len(a), len(b)))
    if len(a) <= 500:
        piece(0)
        return K
    with ThreadPoolExecutor(os.cpu_count()) as pool:
        list(pool.map(piece, range(0, len(a), 500)))
    return K


def covariance(theta, a):
    """A = K + σ_ε² I."""
    A = kernel(theta, a, a)
    A[np.diag_indices_from(A)] = theta["size"] ** 2 + theta["noise"] ** 2
    return A


def score(theta, where, y):
    """The log marginal likelihood, and its slopes in the logarithms of size, reach, memory and noise."""
    X = scaled(theta, where)
    in_time, in_space = (
        squared_distances(X[:, :1], X[:, :1]),
        squared_distances(X[:, 1:], X[:, 1:]),
    )
    r = np.sqrt(3 * (in_time + in_space))
    fall = np.exp(-r)
    K = theta["size"] ** 2 * (1 + r) * fall
    A = K.copy()
    A[np.diag_indices_from(A)] += theta["noise"] ** 2
    factor = cho_factor(A, lower=True, overwrite_a=True)
    alpha = cho_solve(factor, y)
    value = -0.5 * (
        y @ alpha + 2 * np.log(np.diag(factor[0])).sum() + len(y) * np.log(2 * np.pi)
    )
    # ½ (α αᵀ − A⁻¹), against the slope of A in each setting
    push = 0.5 * (np.outer(alpha, alpha) - cho_solve(factor, np.eye(len(y))))
    steep = 3 * theta["size"] ** 2 * fall
    slopes = [
        2 * (push * K).sum(),
        (push * steep * in_space).sum(),
        (push * steep * in_time).sum(),
        2 * theta["noise"] ** 2 * np.trace(push),
    ]
    return value, np.array(slopes)


def finish(theta, a, y, places):
    """The exact mean and variance at `places`, from the factor of A."""
    factor = cho_factor(covariance(theta, a), lower=True, overwrite_a=True)
    cross = kernel(theta, places, a)
    half = solve_triangular(factor[0], cross.T, lower=True, overwrite_b=False)
    return cross @ cho_solve(factor, y), theta["size"] ** 2 - (half**2).sum(axis=0)


class Stopped:
    """A solve that looks at A through directions, one after the other, and may stop after any of them.

    `read` takes one reading at a time, the one with the most variance left, and needs one column of A.
    `step` takes the residual, as conjugate gradients does, and needs a product with all of A.
    """

    def __init__(self, theta, a, y, most):
        self.theta, self.a, self.y = theta, a, y
        self.S, self.AS = (np.zeros((len(y), most), order="F") for _ in range(2))
        self.count, self.residual = 0, y.copy()
        self.left = np.full(len(y), theta["size"] ** 2 + theta["noise"] ** 2)

    def read(self):
        n = int(self.left.argmax())
        column = kernel(self.theta, self.a[n : n + 1], self.a)[0]
        column[n] = self.theta["size"] ** 2 + self.theta["noise"] ** 2
        s = np.zeros(len(self.y))
        s[n] = 1
        self.add(s, column)

    def step(self, A):
        s = self.clean(self.clean(self.residual / np.linalg.norm(self.residual)))
        self.keep(s, A @ s)

    def clean(self, s):
        """s − S (A S)ᵀ s."""
        j = self.count
        return s - self.S[:, :j] @ (self.AS[:, :j].T @ s)

    def add(self, s, As):
        j = self.count
        for _ in range(2):  # twice, against round-off
            known = self.AS[:, :j].T @ s
            s, As = s - self.S[:, :j] @ known, As - self.AS[:, :j] @ known
        self.keep(s, As)

    def keep(self, s, As):
        size = np.sqrt(s @ As)
        self.S[:, self.count], self.AS[:, self.count] = s / size, As / size
        As = self.AS[:, self.count]
        self.residual -= As * (self.S[:, self.count] @ self.y)
        self.left -= As**2
        self.count += 1

    def map(self, cross):
        """Mean and total variance after 1, 2, … directions, (places, count) each; `cross` is K_*X."""
        seen = cross @ self.S[:, : self.count]
        gain = self.S[:, : self.count].T @ self.y
        return np.cumsum(seen * gain, axis=1), self.theta["size"] ** 2 - np.cumsum(
            seen**2, axis=1
        )

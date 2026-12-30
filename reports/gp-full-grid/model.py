"""A Gaussian process on a complete table of days by depths, solved from its two sides.

`Y` has one row per day and one column per depth, so read row by row its covariance is the Kronecker
product K_t ⊗ K_s, plus the same noise on every reading. One small eigendecomposition per side gives
the solve, the score and the error bars. The gradient of the score never differentiates an eigenvector.

The settings, all as logarithms: the memory (days), the reach (in stretched depth, `stretch`), the noise
(°C) and one size (°C) per thermometer.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import solve_triangular
from scipy.optimize import minimize

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


HERE = Path(__file__).resolve().parent
START = CONFIG["start"]
HALF_WAY_M = CONFIG[
    "half_way_m"
]  # the depth at which the stretched axis has slowed down to half
SPARE = CONFIG["spare"]  # the thermometer that went silent
NOISE_FLOOR_C = CONFIG[
    "noise_floor_c"
]  # the accuracy PMEL gives for its better thermometers: https://pmel.noaa.gov/gtmba/node/18
ROUGH = CONFIG[
    "rough"
]  # the order of the Matérn kernel in time and in depth: 1/2 is exp(−distance / width)


def readings():
    """The table (days × depths, °C, NaN where a thermometer was silent) and the depths."""
    table = pd.read_csv(HERE / "data/temperature.csv", index_col="date")
    return table.to_numpy(float), table.columns.to_numpy(float)


def stretch(depth):
    return np.log1p(np.asarray(depth, float) / HALF_WAY_M)


def matern(distance, width, order):
    """The Matérn kernel of order 1/2 or 3/2, and its derivative by the logarithm of the width."""
    a = np.sqrt(2 * order) * np.abs(distance) / width
    if order == 0.5:
        return np.exp(-a), a * np.exp(-a)
    assert order == 1.5, order
    return (1 + a) * np.exp(-a), a**2 * np.exp(-a)


def day_side(days, others, theta, order=ROUGH[0]):
    return matern(np.subtract.outer(days, others), np.exp(theta[0]), order)[0]


def depth_side(depths, others, theta, known, order=ROUGH[1]):
    """`known` are the depths that have a size of their own; between them the size is interpolated."""
    size = [np.interp(d, known, np.exp(theta[3:])) for d in (depths, others)]
    alike = matern(
        np.subtract.outer(stretch(depths), stretch(others)), np.exp(theta[1]), order
    )[0]
    return size[0][:, None] * alike * size[1]


class Grid:
    """The posterior and the score of a table of readings at `depths`.

    NaN marks a hole. Without holes, two eigendecompositions give everything. A few holes are patched
    exactly: with P the inverse for the full grid and m the holes, the inverse for the readings alone is
    P − P_·m P_mm⁻¹ P_m·, which is zero in every hole. `rows` holds P_·m L⁻ᵀ, with P_mm = L Lᵀ.
    """

    def __init__(self, Y, depths, theta, rough=ROUGH):
        self.depths, self.theta = np.asarray(depths, float), np.asarray(theta, float)
        self.rough = rough
        self.days = np.arange(len(Y), dtype=float)
        self.K_t = day_side(self.days, self.days, theta, rough[0])
        self.K_s = depth_side(self.depths, self.depths, theta, self.depths, rough[1])
        self.gamma_t, self.Q_t = np.linalg.eigh(self.K_t)
        self.gamma_s, self.Q_s = np.linalg.eigh(self.K_s)
        self.noisy = np.outer(self.gamma_t, self.gamma_s) + np.exp(2 * theta[2])
        self.holes = np.isnan(Y)
        self.Y = np.where(self.holes, 0, Y)
        self.alpha = self.solve(self.Y)
        self.rows, self.P_mm, self.logdet_holes = (
            np.empty((0, *Y.shape)),
            np.empty((0, 0)),
            0.0,
        )
        if self.holes.any():
            day, depth = np.nonzero(self.holes)
            units = np.zeros((len(day), *Y.shape))
            units[np.arange(len(day)), day, depth] = 1
            columns = self.solve(units)
            self.P_mm = columns[:, day, depth]
            L = np.linalg.cholesky(self.P_mm)
            self.rows = np.tensordot(
                solve_triangular(L, np.eye(len(L)), lower=True), columns, 1
            )
            self.alpha_full = self.alpha
            self.alpha = self.alpha - np.tensordot(
                np.sum(self.rows * self.Y, (1, 2)), self.rows, 1
            )
            self.logdet_holes = 2 * np.sum(np.log(np.diag(L)))

    def solve(self, V):
        """The inverse for the full grid times a table, or times each of a stack of tables."""
        return self.Q_t @ ((self.Q_t.T @ V @ self.Q_s) / self.noisy) @ self.Q_s.T

    def parts(self):
        """The two halves of the score that move with the settings: the fit and the volume."""
        return -0.5 * np.sum(self.Y * self.alpha), -0.5 * (
            np.sum(np.log(self.noisy)) + self.logdet_holes
        )

    def score(self):
        return sum(self.parts()) - 0.5 * np.sum(~self.holes) * np.log(2 * np.pi)

    def gradient(self):
        """∂ log p for every setting, from ∂ log p / ∂K_t and ∂ log p / ∂K_s. No eigenvector moves."""
        weights = np.concatenate([self.alpha[None], self.rows])
        by_day = np.einsum("kad,kbd->ab", weights @ self.K_s, weights, optimize=True)
        by_day -= (self.Q_t * (1 / self.noisy @ self.gamma_s)) @ self.Q_t.T
        by_depth = np.einsum("kad,kae->de", self.K_t @ weights, weights, optimize=True)
        by_depth -= (self.Q_s * (self.gamma_t @ (1 / self.noisy))) @ self.Q_s.T
        d_memory = matern(
            np.subtract.outer(self.days, self.days),
            np.exp(self.theta[0]),
            self.rough[0],
        )[1]
        w, size = stretch(self.depths), np.exp(self.theta[3:])
        d_reach = (
            size[:, None]
            * matern(np.subtract.outer(w, w), np.exp(self.theta[1]), self.rough[1])[1]
            * size
        )
        return np.r_[
            0.5 * np.sum(by_day * d_memory),
            0.5 * np.sum(by_depth * d_reach),
            np.exp(2 * self.theta[2]) * (np.sum(weights**2) - np.sum(1 / self.noisy)),
            np.sum(by_depth * self.K_s, axis=1),
        ]

    def predict(self, depths):
        """Mean and standard deviation of the temperature (without noise), every day at new depths."""
        K_s = depth_side(depths, self.depths, self.theta, self.depths, self.rough[1])
        prior = np.interp(depths, self.depths, np.exp(self.theta[3:])) ** 2
        taught = (
            (self.K_t @ self.Q_t) ** 2 @ (1 / self.noisy) @ ((K_s @ self.Q_s) ** 2).T
        )
        for row in self.rows:  # what the holes did not teach us
            taught -= (self.K_t @ row @ K_s.T) ** 2
        return self.K_t @ self.alpha @ K_s.T, np.sqrt(np.maximum(prior - taught, 0))

    def fill(self):
        """Mean and standard deviation (without noise) in the holes, from the readings around them."""
        covariance = np.linalg.inv(
            self.P_mm
        )  # of what a thermometer would have read there
        mean = -covariance @ self.alpha_full[self.holes]
        return mean, np.sqrt(
            np.maximum(np.diag(covariance) - np.exp(2 * self.theta[2]), 0)
        )


def fit(tables, depths, rough=ROUGH):
    """The settings with the highest score, summed over `tables` that share them and nothing else."""
    start = np.r_[
        np.log([30.0, 0.5, 0.1]), np.log(np.nanstd(np.concatenate(tables), 0))
    ]
    bounds = (
        [(None, None)] * 2
        + [(np.log(NOISE_FLOOR_C), None)]
        + [(None, None)] * len(depths)
    )

    def cost(theta):
        grids = [Grid(Y, depths, theta, rough=rough) for Y in tables]
        return -sum(g.score() for g in grids), -sum(g.gradient() for g in grids)

    found = minimize(
        cost,
        start,
        jac=True,
        method="L-BFGS-B",
        bounds=bounds,
        options=dict(maxiter=300, ftol=1e-10),
    )
    assert found.success, found.message
    return found.x, -found.fun

"""The readings, the kernel, and what a summary of the answer looks like for each family of q(u).

Everything is written for whitened values `w` with `u = L_ZZ w`, because there the prior is `𝒩(0, I)`. With
`U = K_XZ L_ZZ⁻ᵀ`, the readings only enter through sums over them, `UᵀU` and `Uᵀy`, so they are added block by block,
and a pass is hidden by taking its sums away. The best full `q(w)` has the precision `B = I + UᵀU / σ_ε²`.

An inducing variable is a weighted sum of the field over a few nodes. One node is a place, eight nodes are the mean over
a box in space and time.
"""

import json
from pathlib import Path
from typing import NamedTuple

import numpy as np
from scipy.linalg import cholesky, solve_triangular

from geobench.tutorials.globe import equal_area_map
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


HERE = Path(__file__).parent
SEED = CONFIG["seed"]
EARTH = 6371.0
CENTRE = CONFIG["centre"]  # 32° N, 145° W: the middle of the flat map
HOURS = CONFIG["hours"]
SATELLITES = CONFIG["satellites"]
JITTER = CONFIG["jitter"]
BLOCK = CONFIG["block"]
SMALL_PASS = CONFIG[
    "small_pass"
]  # passes with fewer readings than this are never hidden


class Settings(NamedTuple):
    size: float  # kg m⁻²
    reach: float  # km
    memory: float  # hours
    noise: float  # kg m⁻²


GUESS = Settings(*CONFIG["guess"])


class Week(NamedTuple):
    where: np.ndarray  # (N, 3): km east, km north, hours since 17 December 2010, 0 UTC
    vapour: np.ndarray  # (N,), kg m⁻²
    satellite: np.ndarray
    orbit: np.ndarray


def flat(lat, lon):
    """Degrees to km on a flat map that keeps every area."""
    return equal_area_map(lat, lon, CENTRE)


def round_again(x, y):
    """km on the flat map back to degrees."""
    r = np.maximum(np.hypot(x, y), 1e-9)
    c, a0 = 2 * np.arcsin(r / (2 * EARTH)), np.radians(CENTRE[0])
    lat = np.arcsin(np.cos(c) * np.sin(a0) + y * np.sin(c) * np.cos(a0) / r)
    return np.degrees(lat), CENTRE[1] + np.degrees(
        np.arctan2(
            x * np.sin(c), r * np.cos(a0) * np.cos(c) - y * np.sin(a0) * np.sin(c)
        )
    )


def read_week(flags=False):
    """The readings, or with `flags` the places where it rained too hard for one."""
    with np.load(HERE / "data/vapour.npz") as file:
        keep = np.isnan(file["vapour"]) if flags else np.isfinite(file["vapour"])
        where = np.concatenate(
            [
                flat(file["lat"][keep].astype(float), file["lon"][keep]),
                file["hours"][keep, None].astype(float),
            ],
            1,
        )
        return Week(
            where,
            file["vapour"][keep].astype(float),
            file["satellite"][keep].astype(int),
            file["orbit"][keep].astype(int),
        )


def fitted_settings():
    return Settings(**json.loads((HERE / "fits/settings.json").read_text())["settings"])


def gap(a, b, s):
    """The distance in units of the kernel, times √3: hours count as reach / memory kilometres."""
    unit = np.array([s.reach, s.reach, s.memory]) / np.sqrt(3)
    a, b = a / unit, b / unit
    return np.sqrt(
        np.maximum((a**2).sum(1)[:, None] + (b**2).sum(1)[None] - 2 * a @ b.T, 0)
    )


def kernel(a, b, s):
    """Matérn-3/2 in space and time."""
    r = gap(a, b, s)
    return s.size**2 * (1 + r) * np.exp(-r)


# ---- inducing variables


def lattice(low, high, step):
    """The centres of a grid of boxes that covers `low` to `high`, and the exact widths of the boxes."""
    low, high = np.asarray(low, float), np.asarray(high, float)
    count = np.maximum(np.round((high - low) / step), 1).astype(int)
    width = (high - low) / count
    axes = [
        a + w * (np.arange(n) + 0.5) for a, w, n in zip(low, width, count, strict=True)
    ]
    return np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, len(low)), width


class Look(NamedTuple):
    """`u_m = ∑_q w_q f(x_mq)`: where each inducing variable looks."""

    nodes: np.ndarray  # (M, Q, 3)
    weights: np.ndarray  # (Q,)

    def __len__(self):
        return len(self.nodes)

    def cross(self, x, s):
        """cov(f(x), u), (N, M)."""
        return sum(
            w * kernel(x, self.nodes[:, q], s) for q, w in enumerate(self.weights)
        )

    def table(self, s):
        """cov(u, u), (M, M)."""
        K = sum(w * self.cross(self.nodes[:, q], s) for q, w in enumerate(self.weights))
        return (K + K.T) / 2


def places(centres):
    return Look(centres[:, None], np.ones(1))


def averages(centres, width, nodes=2):
    """The mean over a box, by Gauss's rule with `nodes` nodes along each axis."""
    t, w = np.polynomial.legendre.leggauss(nodes)
    steps = np.stack(np.meshgrid(t, t, t, indexing="ij"), -1).reshape(-1, 3) * width / 2
    return Look(
        centres[:, None] + steps,
        np.stack(np.meshgrid(w, w, w, indexing="ij"), -1).reshape(-1, 3).prod(1) / 8,
    )


# ---- the summary


class Summary:
    """The sums over the readings, and the families of q that follow from them."""

    def __init__(self, look, s):
        self.look, self.s = look, s
        self.root = cholesky(
            look.table(s) + JITTER * s.size**2 * np.eye(len(look)), lower=True
        )

    def at(self, x):
        """`U = K_XZ L_ZZ⁻ᵀ`, one row a place."""
        return solve_triangular(self.root, self.look.cross(x, self.s).T, lower=True).T

    def add(self, x, y):
        """`UᵀU`, `Uᵀy`, and the variance that the inducing variables can't see, summed over the readings."""
        G, b, lost = 0.0, 0.0, 0.0
        for i in range(0, len(y), BLOCK):
            U = self.at(x[i : i + BLOCK])
            G, b = G + U.T @ U, b + U.T @ y[i : i + BLOCK]
            lost += len(U) * self.s.size**2 - (U**2).sum()
        return G, b, lost

    def precision(self, G):
        return np.eye(len(G)) + G / self.s.noise**2

    def best(self, G, b):
        """The best mean, and the Cholesky factor of the best precision B."""
        L = cholesky(self.precision(G), lower=True)
        half = solve_triangular(L, b / self.s.noise**2, lower=True)
        return solve_triangular(L, half, lower=True, trans="T"), L

    def one_bar_each(self, G):
        """The best q(u) with one variance per inducing variable, as the covariance of `w`.

        In `u` its precision is diag(L_ZZ⁻ᵀ B L_ZZ⁻¹).
        """
        Li = solve_triangular(self.root, np.eye(len(G)), lower=True)
        return (
            Li / np.einsum("ij,ik,kj->j", Li, self.precision(G), Li, optimize=True)
        ) @ Li.T

    def one_bar_each_white(self, G):
        """The same in `w`: another family, although it has as many numbers."""
        return np.diag(1 / np.diag(self.precision(G)))

    def bound(self, m, S, sums, count, square):
        """The bound on the score, for any q(w) = 𝒩(m, S)."""
        G, b, lost = sums
        fit = square - 2 * m @ b + m @ G @ m + (S * G).sum() + lost
        kl = 0.5 * (np.trace(S) + m @ m - len(m) - np.linalg.slogdet(S)[1])
        return (
            -0.5 * count * np.log(2 * np.pi * self.s.noise**2)
            - 0.5 * fit / self.s.noise**2
            - kl
        )

    def covariance(self, x, S):
        """The covariance of the field at a few places under q."""
        U = self.at(x)
        return kernel(x, x, self.s) - U @ U.T + U @ S @ U.T

    def predict(self, x, m, S):
        U = self.at(x)
        return U @ m, self.s.size**2 - (U**2).sum(1) + ((U @ S) * U).sum(1)


def inverse(L):
    """`(L Lᵀ)⁻¹`."""
    half = solve_triangular(L, np.eye(len(L)), lower=True)
    return half.T @ half


# ---- the exact GP, for a patch


def exact(x, y, s):
    """The Cholesky factor of the readings' covariance, `L⁻¹ y` and the score."""
    A = kernel(x, x, s)
    A[np.diag_indices_from(A)] += s.noise**2
    L = cholesky(A, lower=True, overwrite_a=True, check_finite=False)
    white = solve_triangular(L, y, lower=True, check_finite=False)
    return (
        L,
        white,
        -0.5 * (white @ white + len(y) * np.log(2 * np.pi)) - np.log(np.diag(L)).sum(),
    )


def fit_exact(x, y, start=GUESS):
    """The settings with the highest score, and that score."""
    from scipy.optimize import minimize

    d_space = ((x[:, None, :2] - x[None, :, :2]) ** 2).sum(-1)
    d_time = (x[:, None, 2] - x[None, :, 2]) ** 2
    eye = np.eye(len(y))

    def loss(log):
        s = Settings(*np.exp(log))
        r = np.sqrt(3 * (d_space / s.reach**2 + d_time / s.memory**2))
        slope = s.size**2 * np.exp(-r)
        K = slope * (1 + r)
        L = cholesky(K + s.noise**2 * eye, lower=True)
        inv = inverse(L)
        a = inv @ y
        W = inv - np.outer(a, a)
        value = (
            0.5 * y @ a + np.log(np.diag(L)).sum() + 0.5 * len(y) * np.log(2 * np.pi)
        )
        parts = [
            2 * (W * K).sum(),
            3 * (W * slope * d_space).sum() / s.reach**2,
            3 * (W * slope * d_time).sum() / s.memory**2,
            2 * s.noise**2 * np.trace(W),
        ]
        return value, 0.5 * np.array(parts)

    found = minimize(
        loss,
        np.log(start),
        jac=True,
        method="L-BFGS-B",
        options=dict(maxiter=40, ftol=1e-7),
    )
    return Settings(*np.exp(found.x)), -found.fun

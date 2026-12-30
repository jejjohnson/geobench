"""A week of air pressure as a sum of waves, and with the kernel that was meant.

The pressure less its mean is a Gaussian field with the Matérn-5/2 kernel

    k(r) = σ_f² (1 + √5 r + 5 r² / 3) exp(−√5 r),    r² = d² / ℓ_s² + (t − t')² / ℓ_t²,

d the distance on a flat, equal-area map in km and t in hours, and each reading has its own noise σ_ε.
The waves replace k by U Uᵀ, U with one row a reading and one column a wave, so everything needs B = I + Uᵀ U / σ_ε² and
no table of readings against readings. `Fixed` takes the sines of a box, whose places do not depend on the settings: one
pass over the readings serves every setting. `Random` draws the waves, and a new ℓ moves all of them.
"""

import json
from math import gamma, pi, prod
from pathlib import Path

import numpy as np
from scipy.linalg import blas, cho_factor, cho_solve, lapack, solve_triangular

from geobench.tutorials.globe import equal_area_map
from geobench.tutorials.kernels import squared_distances
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


HERE = Path(__file__).resolve().parent
NAMES = ("size", "reach", "memory", "noise")  # hPa, km, h, hPa
GUESS = CONFIG["guess"]
CENTRE = CONFIG["centre"]  # the middle of the week, h
BLOCK = CONFIG["block"]


def flat(lat, lon):
    """Places on the globe as km on a flat, equal-area map around 41° N, 150° W: to the east and to the north."""
    return np.moveaxis(equal_area_map(lat, lon, (41.0, -150.0)), -1, 0)


def readings():
    """The readings that passed the buddy check: `where` (N, 3) in km, km and hours, `hpa` (N,), `station` (N,)."""
    with np.load(HERE / "data/pressure.npz") as data:
        good = ~data["strange"]
        where = np.stack(
            [*flat(data["lat"][good], data["lon"][good]), data["hour"][good] - CENTRE],
            axis=1,
        )
        return where, data["hpa"][good], data["station"][good]


def lengths(theta, D=3):
    return np.array([theta["reach"], theta["reach"], theta["memory"]][:D])


# ---- the kernel that was meant


def matern(r):
    return (1 + np.sqrt(5) * r + 5 * r**2 / 3) * np.exp(-np.sqrt(5) * r)


def kernel(theta, a, b):
    scale = lengths(theta, a.shape[1])
    return theta["size"] ** 2 * matern(np.sqrt(squared_distances(a / scale, b / scale)))


def exact_score(theta, where, y):
    """The log marginal likelihood and its slopes in the logarithms of the settings, with the full table."""
    scale, D = lengths(theta, where.shape[1]), where.shape[1]
    x = where / scale
    in_space = squared_distances(x[:, :2], x[:, :2])
    in_time = squared_distances(x[:, 2:], x[:, 2:]) if D == 3 else np.zeros((1, 1))
    r = np.sqrt(in_space + in_time)
    K = theta["size"] ** 2 * matern(r)
    # dk / d log ℓ = σ_f² (5 / 3) (1 + √5 r) exp(−√5 r) times the squared distance in that direction
    steep = theta["size"] ** 2 * 5 / 3 * (1 + np.sqrt(5) * r) * np.exp(-np.sqrt(5) * r)
    A = K.copy()
    A[np.diag_indices_from(A)] += theta["noise"] ** 2
    factor = cho_factor(A, lower=True, overwrite_a=True)
    alpha = cho_solve(factor, y)
    value = -0.5 * (
        y @ alpha + 2 * np.log(np.diag(factor[0])).sum() + len(y) * np.log(2 * pi)
    )
    push = 0.5 * (np.outer(alpha, alpha) - cho_solve(factor, np.eye(len(y))))
    slopes = [
        2 * (push * K).sum(),
        (push * steep * in_space).sum(),
        (push * steep * in_time).sum(),
        2 * theta["noise"] ** 2 * np.trace(push),
    ]
    return value, np.array(slopes)


def exact_map(theta, where, y, places):
    """Mean and variance of the field at `places`, with the full table."""
    A = kernel(theta, where, where)
    A[np.diag_indices_from(A)] += theta["noise"] ** 2
    factor = cho_factor(A, lower=True, overwrite_a=True)
    cross = kernel(theta, places, where)
    half = solve_triangular(factor[0], cross.T, lower=True)
    return cross @ cho_solve(factor, y), theta["size"] ** 2 - (half**2).sum(axis=0)


# ---- a sum of waves


def density(theta, w):
    """The spectral density of the Matérn-5/2 kernel at the waves w (J, D), in radians per km and per hour."""
    scale = lengths(theta, w.shape[1])
    D, nu = w.shape[1], 2.5
    front = 2**D * pi ** (D / 2) * gamma(nu + D / 2) * (2 * nu) ** nu / gamma(nu)
    return (
        theta["size"] ** 2
        * np.prod(scale)
        * front
        * (2 * nu + ((w * scale) ** 2).sum(axis=1)) ** (-nu - D / 2)
    )


def blocks(N):
    return (slice(first, first + BLOCK) for first in range(0, N, BLOCK))


def mirror(G):
    """The whole of a symmetric matrix of which BLAS filled the upper half."""
    lower = np.tril_indices_from(G, -1)
    G[lower] = G.T[lower]
    return G


class Fixed:
    """The first m_d sines in each direction of a box that reaches from −L_d to L_d."""

    def __init__(self, half_widths, modes):
        self.L, self.J = np.asarray(half_widths, float), prod(modes)
        steps = [
            np.arange(1, m + 1) * pi / (2 * L)
            for m, L in zip(modes, self.L, strict=True)
        ]
        self.w = np.stack(np.meshgrid(*steps, indexing="ij"), axis=-1).reshape(
            self.J, -1
        )
        self.steps = steps

    def bare(self, where):
        """Φ, the sines without the settings: (N, J)."""
        out = np.ones((len(where), 1))
        for d, w in enumerate(self.steps):
            one = np.sin(np.outer(where[:, d] + self.L[d], w)) / np.sqrt(self.L[d])
            out = (out[:, :, None] * one[:, None, :]).reshape(len(where), -1)
        return out

    def __call__(self, theta, where):
        return self.bare(where) * np.sqrt(density(theta, self.w))

    def pass_over(self, where, y):
        """The one pass over the readings: Φᵀ Φ, Φᵀ y, yᵀ y and N. The sums of two sets of readings add up."""
        G, b = np.zeros((self.J, self.J), order="F"), np.zeros(self.J)
        for s in blocks(len(y)):
            phi = self.bare(where[s])
            G = blas.dsyrk(1.0, phi.T, beta=1.0, c=G, overwrite_c=True)
            b += phi.T @ y[s]
        return mirror(G), b, y @ y, len(y)

    def with_settings(self, theta, sums):
        """Uᵀ U, Uᵀ y, yᵀ y and N from those of the bare sines."""
        G, b, yy, N = sums
        root = np.sqrt(density(theta, self.w))
        return G * root[:, None] * root, b * root, yy, N

    def score(self, theta, sums):
        """The log marginal likelihood and its slopes in the logarithms of the settings, without the readings."""
        solved = Weights(*self.with_settings(theta, sums), theta["noise"])
        # the slope in log S_j is ½ (b_j² − 1 + (B⁻¹)_jj)
        push = 0.5 * (solved.mean**2 - 1 + np.diag(solved.inverse()))
        return solved.score, np.array(
            [*(push @ slope for slope in self.by_log(theta)), solved.noise_slope()]
        )

    def by_log(self, theta):
        """The slopes of log S at every wave in the logarithms of the size, the reach and the memory."""
        parts = (self.w * lengths(theta)) ** 2
        bend = (5 + 3) / (5 + parts.sum(axis=1))  # 2 (ν + D/2) / (2ν + |w|²)
        return (
            np.full(self.J, 2.0),
            2 - bend * parts[:, :2].sum(axis=1),
            1 - bend * parts[:, 2],
        )


class Random:
    """F / 2 waves drawn from the spectral density, each one as a cosine and a sine."""

    def __init__(self, F, seed, D=3):
        rng = np.random.default_rng(seed)
        self.J = F
        # Student-t with 5 degrees of freedom, for lengthscales of one
        self.w = rng.normal(size=(F // 2, D)) / np.sqrt(
            rng.chisquare(5, size=(F // 2, 1)) / 5
        )

    def __call__(self, theta, where):
        turns = where @ (self.w / lengths(theta, self.w.shape[1])).T
        return (
            theta["size"]
            * np.sqrt(2 / self.J)
            * np.concatenate([np.cos(turns), np.sin(turns)], axis=1)
        )

    def pass_over(self, theta, where, y):
        """Uᵀ U, Uᵀ y, yᵀ y and N for these lengthscales."""
        G, b = np.zeros((self.J, self.J), order="F"), np.zeros(self.J)
        for s in blocks(len(y)):
            U = self(theta, where[s])
            G = blas.dsyrk(1.0, U.T, beta=1.0, c=G, overwrite_c=True)
            b += U.T @ y[s]
        return mirror(G), b, y @ y, len(y)

    def score(self, theta, where, y):
        """The log marginal likelihood and its slopes: two passes over the readings for each setting."""
        sums = self.pass_over(theta, where, y)
        solved = Weights(*sums, theta["noise"])
        inverse, half = solved.inverse(), self.J // 2
        size = solved.mean @ solved.mean - self.J + np.trace(inverse)
        scaled = self.w / lengths(theta)
        reach = memory = 0.0
        for s in blocks(len(y)):
            U = self(theta, where[s])
            # ∂ score / ∂U = α bᵀ − A⁻¹ U, with α = (y − U b) / σ² and A⁻¹ U = U B⁻¹ / σ²
            push = (
                np.outer(y[s] - U @ solved.mean, solved.mean) - U @ inverse
            ) / theta["noise"] ** 2
            # a longer lengthscale turns each wave back: d cos a = a_d sin a, d sin a = −a_d cos a
            turn = push[:, :half] * U[:, half:] - push[:, half:] * U[:, :half]
            reach += (turn * (where[s, :2] @ scaled[:, :2].T)).sum()
            memory += (turn * (where[s, 2:] @ scaled[:, 2:].T)).sum()
        return solved.score, np.array([size, reach, memory, solved.noise_slope()])


class Weights:
    """The posterior of one weight a wave, from Uᵀ U, Uᵀ y, yᵀ y and N, with the score."""

    def __init__(self, G, b, yy, N, noise):
        B = G / noise**2
        B[np.diag_indices_from(B)] += 1
        self.factor = cho_factor(B, lower=True, overwrite_a=True)
        self.mean = cho_solve(self.factor, b) / noise**2
        logdet = 2 * np.log(np.diag(self.factor[0])).sum() + 2 * N * np.log(noise)
        self.score = -0.5 * (
            (yy - b @ self.mean) / noise**2 + logdet + N * np.log(2 * pi)
        )
        # Uᵀ U b = Uᵀ y − σ² b, so |y − U b|² = yᵀ y − bᵀ Uᵀ y − σ² |b|²
        self.misfit = yy - b @ self.mean - noise**2 * self.mean @ self.mean
        self.N, self.noise, self._inverse = N, noise, None

    def inverse(self):
        if self._inverse is None:
            lower = lapack.dpotri(self.factor[0], lower=True)[0]
            self._inverse = mirror(np.asfortranarray(np.tril(lower).T))
        return self._inverse

    def noise_slope(self):
        """d score / d log σ_ε."""
        return self.misfit / self.noise**2 - (
            self.N - len(self.mean) + np.trace(self.inverse())
        )

    def map(self, U):
        """Mean and variance of the field where the waves are U."""
        half = solve_triangular(self.factor[0], U.T, lower=True)
        return U @ self.mean, (half**2).sum(axis=0)


def settings(way):
    return json.loads((HERE / f"fits/{way}.json").read_text())["settings"]

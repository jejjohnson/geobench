"""The temperature of the stratosphere as a Gaussian field on a sphere and in time, summarised by waves.

    k = σ_f² m₅(|x − x'| / ℓ_s) m₃(|t − t'| / ℓ_t)
    m₅(r) = (1 + √5 r + 5 r² / 3) exp(−√5 r),    m₃(r) = (1 + √3 r) exp(−√3 r)

with x a point on the unit sphere (so |x − x'| is the straight line through the Earth, in Earth radii), t in days, and
an independent noise σ_ε. The summary holds one number for each spherical harmonic up to degree L times each wave that
fits into an interval around the 25 days (variational Fourier features, Hensman et al., 2017; Dutordoir et al., 2020).
Their covariance K_ZZ is a diagonal over the harmonics times a diagonal plus rank two over the waves.

The harmonics and the waves do not know the settings, so one pass over the readings serves every setting.
"""

import json
from math import pi, sqrt
from pathlib import Path

import numpy as np
from scipy.linalg import blas, cho_factor, cho_solve, lapack, solve_triangular

from geobench.tutorials.globe import on_globe
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


HERE = Path(__file__).resolve().parent
EARTH = 6371.0  # km
DAYS = CONFIG["days"]
NAMES = ("size", "reach", "memory", "noise")  # K, Earth radii, days, K
BLOCK = CONFIG["block"]


def grid(lat, lon):
    """Every latitude with every longitude."""
    return on_globe(*(g.ravel() for g in np.meshgrid(lat, lon, indexing="ij")))


def readings():
    """The readings that passed the buddy check: places (N, 3), days (N,), kelvin (N,), mission (N,)."""
    with np.load(HERE / "data/warming.npz") as data:
        good = ~data["strange"]
        lat, lon = (data[name][good].astype(float) for name in ("lat", "lon"))
        return (
            on_globe(lat, lon),
            data["hour"][good] / 24.0,
            data["kelvin"][good].astype(float),
            data["mission"][good],
        )


# ---- the kernel that was meant


def in_space(r):
    return (1 + sqrt(5) * r + 5 * r**2 / 3) * np.exp(-sqrt(5) * r)


def in_time(r):
    return (1 + sqrt(3) * r) * np.exp(-sqrt(3) * r)


def apart(a, b):
    """Straight distances between points of the unit sphere."""
    return np.sqrt(np.maximum(2 - 2 * a @ b.T, 0))


def kernel(theta, a, s, b, t):
    """Covariances of the field at the places a and days s with the places b and days t."""
    lag = np.abs(np.subtract.outer(s, t)) / theta["memory"]
    return theta["size"] ** 2 * in_space(apart(a, b) / theta["reach"]) * in_time(lag)


# ---- waves on the sphere


def harmonics(places, L):
    """The real spherical harmonics up to degree L, orthonormal on the unit sphere: (N, (L + 1)²), in the order
    ℓ² + ℓ + m with the sines at m < 0."""
    z, N = np.clip(places[:, 2], -1, 1), len(places)
    around, flat = (
        np.arctan2(places[:, 1], places[:, 0]),
        np.sqrt(np.maximum(1 - z**2, 0)),
    )
    out, top = np.empty((N, (L + 1) ** 2)), np.full(N, 1 / sqrt(4 * pi))
    for m in range(L + 1):
        if m:
            top = top * flat * sqrt((2 * m + 1) / (2 * m))
        c, s = sqrt(2 if m else 1) * np.cos(m * around), sqrt(2) * np.sin(m * around)
        before, now = np.zeros(N), top
        for deg in range(m, L + 1):
            out[:, deg * deg + deg + m] = now * c
            if m:
                out[:, deg * deg + deg - m] = now * s
            up = deg + 1
            a = sqrt((4 * up**2 - 1) / (up**2 - m**2))
            b = sqrt((deg**2 - m**2) / (4 * deg**2 - 1)) if deg > m else 0.0
            before, now = now, a * (z * now - b * before)
    return out


def degrees(L):
    return np.repeat(np.arange(L + 1), 2 * np.arange(L + 1) + 1)


NODES, WEIGHTS = np.polynomial.legendre.leggauss(400)


def spectrum(reach, L):
    """Funk and Hecke: the variance that a kernel of size one gives to each harmonic of degree 0, …, L."""
    value = WEIGHTS * in_space(np.sqrt(np.maximum(2 - 2 * NODES, 0)) / reach)
    before, now, out = np.ones_like(NODES), NODES, []
    for deg in range(L + 1):
        out.append(2 * pi * value @ before)
        before, now = (
            now,
            ((2 * deg + 3) * NODES * now - (deg + 1) * before) / (deg + 2),
        )
    return np.maximum(out, 0)


def roots(theta, L):
    """The root of the variance of each harmonic up to degree L."""
    return theta["size"] * np.sqrt(spectrum(theta["reach"], L)[degrees(L)])


# ---- waves in time


class Waves:
    """One, and F pairs of a cosine and a sine, that fit into [low, high] (days)."""

    def __init__(self, low, high, F):
        self.low, self.long = low, high - low
        self.w = 2 * pi * np.arange(1, F + 1) / self.long
        self.T = 2 * F + 1

    def __call__(self, days):
        turns = np.outer(days - self.low, self.w)
        out = np.ones((len(days), self.T))
        out[:, 1::2], out[:, 2::2] = np.cos(turns), np.sin(turns)
        return out

    def covariance(self, memory):
        """K_ZZ for a Matérn-3/2 kernel of size one: a diagonal, and a rank of two from the left end."""
        rate = sqrt(3) / memory
        density = (
            4
            * rate**3
            / (rate**2 + np.concatenate([[0], np.repeat(self.w, 2)]) ** 2) ** 2
        )
        diagonal = self.long / (2 * density)
        diagonal[0] *= 2
        value, slope = np.ones(self.T), np.zeros(self.T)
        value[2::2], slope[2::2] = 0, self.w / rate
        return np.diag(diagonal) + np.outer(value, value) + np.outer(slope, slope)


# ---- the summary


def mirror(G):
    """The whole of a symmetric matrix of which BLAS filled the upper half."""
    lower = np.tril_indices_from(G, -1)
    G[lower] = G.T[lower]
    return G


class Summary:
    """One number for each harmonic up to degree L and each wave in time. `sums` holds what is left of the readings."""

    def __init__(self, L, waves):
        self.L, self.waves, self.S = L, waves, (L + 1) ** 2
        self.M = self.S * waves.T

    def bare(self, places, days):
        """The harmonics times the waves, without any setting: (N, M)."""
        both = harmonics(places, self.L)[:, :, None] * self.waves(days)[:, None, :]
        return both.reshape(len(days), self.M)

    def pass_over(self, places, days, y):
        """Φᵀ Φ, Φᵀ y, yᵀ y and N. The sums of two sets of readings add up."""
        G, b = np.zeros((self.M, self.M), order="F"), np.zeros(self.M)
        for first in range(0, len(y), BLOCK):
            s = slice(first, first + BLOCK)
            phi = self.bare(places[s], days[s])
            G = blas.dsyrk(1.0, phi.T, beta=1.0, c=G, overwrite_c=True)
            b += phi.T @ y[s]
        return mirror(G), b, y @ y, len(y)

    def half(self, theta):
        """K_ZZ⁻¹ in two halves: the root of each harmonic's variance, and the triangle of the waves."""
        return roots(theta, self.L), np.linalg.cholesky(
            self.waves.covariance(theta["memory"])
        )

    def whiten(self, theta, rows):
        """U = K_XZ L⁻ᵀ, from the bare features in the rows."""
        root, triangle = self.half(theta)
        cube = rows.reshape(-1, self.waves.T).T
        cube = solve_triangular(triangle, cube, lower=True).T.reshape(
            len(rows), self.S, self.waves.T
        )
        return (cube * root[:, None]).reshape(len(rows), self.M)

    def solve(self, theta, sums, prior=False):
        """The best summary for these settings. With `prior`, the waves are the prior itself (tutorial 9.4)."""
        G, b, yy, N = sums
        inner = self.whiten(theta, self.whiten(theta, G).T)
        return Solved(self, theta, inner, self.whiten(theta, b[None])[0], yy, N, prior)


class Cap(Summary):
    """The same for a cap around the pole only (`cap` degrees wide), with fewer numbers: the mixtures of harmonics that
    hold more than `cut` of their square inside the cap (Slepian functions). They need the settings beforehand."""

    def __init__(self, L, waves, theta, cap=50.0, cut=0.05):
        # Gauss and Legendre along the axis, equal steps around it: exact for products of two harmonics
        z, w = np.polynomial.legendre.leggauss(L + 1)
        low = np.cos(np.radians(cap))
        z, w = low + (z + 1) / 2 * (1 - low), w * (1 - low) / 2
        around = np.arange(2 * L + 2) * pi / (L + 1)
        nodes = on_globe(
            np.repeat(np.degrees(np.arcsin(z)), len(around)),
            np.tile(np.degrees(around), len(z)),
        )
        Y = harmonics(nodes, L)
        inside, C = np.linalg.eigh(
            (Y * np.repeat(w * pi / (L + 1), len(around))[:, None]).T @ Y
        )
        self.inside, self.all = inside[::-1], C[:, ::-1]
        C = self.all[:, self.inside > cut]
        # u = Cᵀ c with c the coefficients of the field: K_ZZ = Cᵀ a C, K_XZ = Y a C, U = K_XZ L⁻ᵀ
        a = roots(theta, L) ** 2
        triangle = np.linalg.cholesky((C.T * a) @ C)
        self.mix = solve_triangular(triangle, C.T * a, lower=True).T
        self.L, self.waves, self.S = L, waves, C.shape[1]
        self.M = self.S * waves.T

    def bare(self, places, days):
        both = (harmonics(places, self.L) @ self.mix)[:, :, None] * self.waves(days)[
            :, None, :
        ]
        return both.reshape(len(days), self.M)

    def half(self, theta):
        return np.ones(self.S), np.linalg.cholesky(
            self.waves.covariance(theta["memory"])
        )


class Solved:
    """The posterior of the whitened summary w ~ N(0, I), with the bound on the score."""

    def __init__(self, summary, theta, G, b, yy, N, prior):
        self.summary, self.theta, self.N, self.prior = summary, theta, N, prior
        noise = theta["noise"]
        self.lost = N * theta["size"] ** 2 - np.trace(
            G
        )  # the variance of the readings that the waves cannot see
        self.B = G / noise**2
        self.B[np.diag_indices_from(self.B)] += 1
        self.factor = cho_factor(self.B, lower=True)
        self.mean = cho_solve(self.factor, b) / noise**2
        logdet = 2 * np.log(np.diag(self.factor[0])).sum() + 2 * N * np.log(noise)
        self.score = -0.5 * (
            (yy - b @ self.mean) / noise**2 + logdet + N * np.log(2 * pi)
        )
        if not prior:
            self.score -= self.lost / (2 * noise**2)
        # Uᵀ U w = Uᵀ y − σ² w, so |y − U w|² = yᵀ y − wᵀ Uᵀ y − σ² |w|²
        self.misfit = yy - b @ self.mean - noise**2 * self.mean @ self.mean

    def slopes(self):
        """The slopes of the score in the logarithms of the settings.

        A change of K_ZZ is L D Lᵀ in whitened form, and the slope is the sum of H × D with
        H = −½ (B⁻¹ + w wᵀ + B − 2 I), or −½ (B⁻¹ + w wᵀ − I) if the waves are the prior.
        """
        theta, S, T = self.theta, self.summary.S, self.summary.waves.T
        inverse = mirror(
            np.asfortranarray(np.tril(lapack.dpotri(self.factor[0], lower=True)[0]).T)
        )
        unseen = np.trace(inverse)
        H = inverse
        H += np.outer(self.mean, self.mean)
        if not self.prior:
            H += self.B
        H[np.diag_indices_from(H)] -= 1 if self.prior else 2
        H *= -0.5
        step = 1e-5
        up, down = (
            np.log(spectrum(theta["reach"] * np.exp(e), self.summary.L))
            for e in (step, -step)
        )
        by_degree = ((up - down) / (2 * step))[degrees(self.summary.L)]
        up, down = (
            self.summary.waves.covariance(theta["memory"] * np.exp(e))
            for e in (step, -step)
        )
        triangle = np.linalg.cholesky(self.summary.waves.covariance(theta["memory"]))
        half = solve_triangular(triangle, (up - down) / (2 * step), lower=True)
        by_wave = solve_triangular(triangle, half.T, lower=True)
        size = -2 * np.trace(H)  # K_ZZ of a harmonic is one over its variance
        noise = self.misfit / theta["noise"] ** 2 - (self.N - len(self.mean) + unseen)
        if not self.prior:
            size -= self.N * (theta["size"] / theta["noise"]) ** 2
            noise += self.lost / theta["noise"] ** 2
        reach = np.diag(H).reshape(S, T).sum(axis=1) @ -by_degree
        memory = sum(
            (H[i : i + T, i : i + T] * by_wave).sum() for i in range(0, S * T, T)
        )
        return np.array([size, reach, memory, noise])

    def map(self, places, days):
        """Mean and variance of the field."""
        mean, variance = np.empty(len(days)), np.empty(len(days))
        for first in range(0, len(days), BLOCK):
            s = slice(first, first + BLOCK)
            U = self.summary.whiten(self.theta, self.summary.bare(places[s], days[s]))
            half = solve_triangular(self.factor[0], U.T, lower=True)
            mean[s], variance[s] = U @ self.mean, (half**2).sum(axis=0)
            if not self.prior:
                variance[s] += self.theta["size"] ** 2 - (U**2).sum(axis=1)
        return mean, variance


# ---- the full table


def exact(theta, places, days, y, new=None, new_days=None):
    """The score with the full table, and the map at new places."""
    A = kernel(theta, places, days, places, days)
    A[np.diag_indices_from(A)] += theta["noise"] ** 2
    factor = cho_factor(A, lower=True, overwrite_a=True)
    alpha = cho_solve(factor, y)
    score = -0.5 * (
        y @ alpha + 2 * np.log(np.diag(factor[0])).sum() + len(y) * np.log(2 * pi)
    )
    if new is None:
        return score
    cross = kernel(theta, new, new_days, places, days)
    half = solve_triangular(factor[0], cross.T, lower=True)
    return score, cross @ alpha, theta["size"] ** 2 - (half**2).sum(axis=0)


# ---- what the stages share

GUESS = CONFIG["guess"]
# degree L and pairs of waves F. The interval leaves 8 days free at both ends, where the waves would meet themselves
SIZES = CONFIG["sizes"]
INTERVAL = (-CONFIG["beyond"], DAYS + CONFIG["beyond"])
NORTH = np.sin(np.radians(CONFIG["north"]))


def day_of(days):
    """The number of the day. A few files of the first day start some seconds before midnight."""
    return np.floor(days).astype(int).clip(0, DAYS - 1)


def summary(size):
    L, F = SIZES[size]
    return Summary(L, Waves(*INTERVAL, F))


def cap_summary(theta):
    """The readings north of 40° N (50° from the pole) in 142 mixtures of the harmonics up to degree 24."""
    return Cap(24, Waves(*INTERVAL, 18), theta)


def settings(way):
    return json.loads((HERE / f"fits/{way}.json").read_text())["settings"]


def save(name, out):
    (HERE / "fits").mkdir(exist_ok=True)
    (HERE / f"fits/{name}.json").write_text(json.dumps(out, indent=1) + "\n")

"""The warm layer under the Arctic ice: the kernel, the summary at M places, and samples that are functions.

The temperature at x = (east, north, day, depth) is T(x) = m(z) + s(z) (g(x) + ripples), with m and s the mean and the
spread of the profiles at each depth. g is a Gaussian field with the Matérn-5/2 kernel

    k(ρ) = 1 · σ² (1 + √5 ρ + 5 ρ² / 3) exp(−√5 ρ),    ρ² = d² / ℓ² + Δt² / τ² + Δz² / ℓ_z².

A visit is what one instrument measured in four days, about 20 km of drift. Its mean profile has L = 65 depths, and
ripples of its own with the covariance R = σ_r² (Matérn-3/2 of Δz / ℓ_r) + σ_ε² I. So the noise of all visits is made
of the same small block, and we whiten the profiles with its Cholesky factor.
"""

import json
from pathlib import Path

import numpy as np
from scipy.linalg import blas, cho_solve, cholesky, solve_triangular

from geobench.tutorials.kernels import matern, squared_distances
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


HERE = Path(__file__).resolve().parent
NAMES = ("size", "reach", "memory", "tall", "ripple", "ripple_tall", "noise")
GUESS = CONFIG["guess"]
VISIT = CONFIG["visit"]  # days
SOUTHERN = CONFIG[
    "southern"
]  # km: the profiles beyond this line are in Fram Strait, where the water comes in


def profiles():
    with np.load(HERE / "data/profiles.npz") as data:
        keep = data["y"] > SOUTHERN
        out = {
            name: data[name][keep].astype(float)
            for name in ("x", "y", "day", "instrument", "celsius")
        }
        return out | {"depth": data["depth"].astype(float)}


class Visits:
    """The mean profile of each visit: `place` (V, 3), `instrument` (V,), `celsius` and `g` (V, L), and m, s, z (L,)."""

    def __init__(self):
        data = profiles()
        key = data["instrument"] * 10_000 + data["day"] // VISIT
        _, first, which, count = np.unique(
            key, return_index=True, return_inverse=True, return_counts=True
        )
        mean = lambda a: (
            np.stack([np.bincount(which, column) for column in a.T], axis=1)
            / count[:, None]
        )
        self.place = mean(np.stack([data["x"], data["y"], data["day"]], axis=1))
        self.celsius, self.instrument, self.z = (
            mean(data["celsius"]),
            data["instrument"][first].astype(int),
            data["depth"],
        )
        self.count = count
        # every instrument counts the same, or most of the mean would be the Beaufort Sea
        weight = 1 / np.bincount(self.instrument)[self.instrument]
        weight /= weight.sum()
        self.m = weight @ self.celsius
        self.s = np.sqrt(weight @ (self.celsius - self.m) ** 2)
        self.g = (self.celsius - self.m) / self.s


def lengths(theta):
    return np.array([theta["reach"], theta["reach"], theta["memory"], theta["tall"]])


def kernel(theta, a, b, nu=2.5):
    return theta["size"] ** 2 * matern(
        np.sqrt(squared_distances(a / lengths(theta), b / lengths(theta))), 1.0, nu
    )


def ripples(theta, z):
    """R (L, L), the covariance of what belongs to one visit only."""
    return theta["ripple"] ** 2 * matern(
        np.abs(z[:, None] - z) / theta["ripple_tall"], 1.0, 1.5
    ) + theta["noise"] ** 2 * np.eye(len(z))


def inputs(place, z):
    """Every place at every depth, (V L, 4)."""
    return np.concatenate(
        [np.repeat(place, len(z), axis=0), np.tile(z, len(place))[:, None]], axis=1
    )


def covariance(theta, place, z, nu=2.5):
    """A, the covariance of the visits' profiles with the full table."""
    x = inputs(place, z)
    A = kernel(theta, x, x, nu)
    R = ripples(theta, z)
    for v in range(len(place)):
        own = slice(v * len(z), (v + 1) * len(z))
        A[own, own] += R
    return A


def exact_score(theta, place, z, g, nu=2.5):
    factor = cholesky(
        covariance(theta, place, z, nu),
        lower=True,
        overwrite_a=True,
        check_finite=False,
    )
    half = solve_triangular(factor, g.ravel(), lower=True, check_finite=False)
    return (
        -0.5 * half @ half
        - np.log(np.diag(factor)).sum()
        - 0.5 * g.size * np.log(2 * np.pi)
    )


# ---- the summary: what the visits say about g at M places


def choose(theta, x, M):
    """The M rows of x that a pivoted Cholesky factor of the kernel takes one after the other, the least known first."""
    left, U, chosen = np.full(len(x), theta["size"] ** 2), np.zeros((len(x), M)), []
    for j in range(M):
        i = int(left.argmax())
        chosen.append(i)
        U[:, j] = (
            kernel(theta, x, x[i : i + 1])[:, 0] - U[:, :j] @ U[i, :j]
        ) / np.sqrt(left[i])
        left = np.maximum(left - U[:, j] ** 2, 0)
    return x[chosen]


class Places:
    """The M inducing places Z, with K_ZZ = L Lᵀ."""

    def __init__(self, theta, Z, jitter=1e-6):
        self.theta, self.Z = theta, Z
        K = kernel(theta, Z, Z)
        K[np.diag_indices_from(K)] += jitter * theta["size"] ** 2
        self.L = cholesky(K, lower=True)

    def features(self, x):
        """U = K_XZ L⁻ᵀ, (N, M)."""
        return solve_triangular(
            self.L, kernel(self.theta, self.Z, x), lower=True, check_finite=False
        ).T


class Waves:
    """F waves shared by all draws, as cosines and sines: the prior as a sum of F patterns, U Uᵀ ≈ K."""

    def __init__(self, theta, F, seed):
        rng = np.random.default_rng(seed)
        self.theta, self.w = theta, student(rng, (F // 2,)) / lengths(theta)

    def features(self, x):
        turns = x @ self.w.T
        return (
            self.theta["size"]
            * np.sqrt(1 / len(self.w))
            * np.concatenate([np.cos(turns), np.sin(turns)], axis=1)
        )


def student(rng, shape):
    """Wavenumbers of the Matérn-5/2 kernel with lengthscales of one: a Student-t with 5 degrees of freedom, (*shape, 4)."""
    return rng.normal(size=(*shape, 4)) / np.sqrt(
        rng.chisquare(5, size=(*shape, 1)) / 5
    )


def whitened(theta, features, place, z):
    """The features of every visit, with its ripples and noise taken to one: (V, L, columns)."""
    root = cholesky(ripples(theta, z), lower=True)
    out = []
    for first in range(0, len(place), 64):
        some = place[first : first + 64]
        U = features(inputs(some, z)).reshape(len(some), len(z), -1)
        out.append(
            solve_triangular(root, U.transpose(1, 0, 2).reshape(len(z), -1), lower=True)
            .reshape(len(z), len(some), -1)
            .transpose(1, 0, 2)
        )
    return np.concatenate(out)


class Weights:
    """The posterior 𝒩(mean, B⁻¹) of one weight a pattern, B = I + Uᵀ U with whitened U: (N, M), and the whitened y."""

    def __init__(self, G, b):
        self.factor = cholesky(G + np.eye(len(b)), lower=True)
        self.mean = cho_solve((self.factor, True), b)

    def draw(self, rng, S):
        """(M, S)."""
        return self.mean[:, None] + solve_triangular(
            self.factor.T, rng.normal(size=(len(self.mean), S)), lower=False
        )

    def map(self, U):
        """Mean and variance of what the patterns say."""
        return U @ self.mean, (solve_triangular(self.factor, U.T, lower=True) ** 2).sum(
            axis=0
        )


def gram(U):
    G = blas.dsyrk(1.0, U.T.copy(order="F"), lower=True)
    return np.tril(G) + np.tril(G, -1).T


def bound(theta, U, white, z, visits):
    """The bound ℱ on the log marginal likelihood, and the score without its fine."""
    B = cholesky(gram(U) + np.eye(U.shape[1]), lower=True)
    half = solve_triangular(B, U.T @ white, lower=True)
    root = cholesky(ripples(theta, z), lower=True)
    fit = (
        -0.5 * (white @ white - half @ half)
        - np.log(np.diag(B)).sum()
        - visits * np.log(np.diag(root)).sum()
        - 0.5 * len(white) * np.log(2 * np.pi)
    )
    x = np.stack([np.zeros(len(z))] * 3 + [z], axis=1)
    whole = visits * np.trace(cho_solve((root, True), kernel(theta, x, x)))
    return fit - 0.5 * (whole - (U**2).sum()), fit


# ---- samples that are functions


class Samples:
    """S draws of g: F waves of their own for each draw, and one weight for each of the M places.

    `u` (M, S) are draws of the summary. Without it, the functions are draws of the prior.
    """

    def __init__(self, theta, F, S, rng, places=None, weights=None):
        self.theta, self.F = theta, F
        self.w = (student(rng, (S, F)) / lengths(theta)).astype("f4")
        self.b, self.a = (
            rng.uniform(0, 2 * np.pi, (S, F)).astype("f4"),
            rng.normal(size=(S, F)).astype("f4"),
        )
        self.Z = self.v = None
        if places is not None:
            u = places.L @ weights.draw(rng, S)
            there = self.waves(places.Z).T + np.sqrt(1e-6) * theta["size"] * rng.normal(
                size=u.shape
            )
            self.Z, self.v = places.Z, cho_solve((places.L, True), u - there)

    def waves(self, x):
        """f₀, (S, N)."""
        x = x.astype("f4")
        out = np.stack(
            [
                np.cos(x @ w.T + b) @ a
                for w, b, a in zip(self.w, self.b, self.a, strict=True)
            ]
        )
        return self.theta["size"] * np.sqrt(2 / self.F) * out.astype(float)

    def __call__(self, x):
        """(S, N)."""
        out = self.waves(x)
        return (
            out if self.v is None else out + (kernel(self.theta, x, self.Z) @ self.v).T
        )


def settings():
    return json.loads((HERE / "fits/settings.json").read_text())["settings"]

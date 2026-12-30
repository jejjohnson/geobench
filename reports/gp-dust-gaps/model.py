"""The readings, the kernel, and a Gaussian process with a low rank for the plume and neighbours for the rest.

With the patterns `U = K_XZ L_Z⁻ᵀ` of M inducing places, the covariance of the readings is

    A  = U Uᵀ + R,      R = K_XX − U Uᵀ + σ² I
    Ã  = U Uᵀ + R̃,      R̃⁻¹ = (I − B)ᵀ D⁻¹ (I − B)

where row i of B holds the weights of the m earlier readings that are most related to reading i in the remainder R.
M = 0 leaves only neighbours, and m = 0 only the inducing places with the right variance at each reading (FITC).
"""

from functools import partial
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.linalg import cho_solve, solve_triangular
from scipy.optimize import minimize

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


jax.config.update("jax_enable_x64", True)
HERE = Path(__file__).resolve().parent
BATCH = CONFIG["batch"]
WEST, SOUTH, WIDE, HIGH = (
    CONFIG["west"],
    CONFIG["south"],
    CONFIG["wide"],
    CONFIG["high"],
)
EAST_KM, NORTH_KM = (
    111.32 * np.cos(np.deg2rad(CONFIG["middle_latitude"])),
    CONFIG["north_km"],
)
FIRST_GUESS = CONFIG["first_guess"]
# (inducing places, neighbours): "neighbours" and "inducing" get as much work per reading as "both"
WAYS = CONFIG["ways"]


class Day(NamedTuple):
    """The readings of one day in a random order: places in km, and y = log(0.3 + depth) minus its mean."""

    x: np.ndarray
    y: np.ndarray
    lon: np.ndarray
    lat: np.ndarray
    mean: float


def km(lon, lat):
    return np.stack(
        [EAST_KM * (np.asarray(lon) + 38), NORTH_KM * (np.asarray(lat) - 18.5)], axis=-1
    )


def read(day, every=1, keep=None):
    """One day; `every=3` is the small patch of the page, and `keep(lon, lat)` leaves readings out."""
    with np.load(HERE / "data/dust.npz") as file:
        depth, lon, lat = (
            file["depth"][list(file["days"]).index(day)].astype(float),
            file["lon"],
            file["lat"],
        )
    mean = np.log(0.3 + depth[np.isfinite(depth)]).mean() if keep is None else None
    first = 1 if every > 1 else 0
    depth, lon, lat = (
        depth[first::every, first::every],
        lon[first::every],
        lat[first::every],
    )
    row, column = np.nonzero(np.isfinite(depth))
    lon, lat, y = lon[column], lat[row], np.log(0.3 + depth[row, column])
    if keep is not None:
        rows = keep(lon, lat)
        lon, lat, y = lon[rows], lat[rows], y[rows]
        mean = y.mean()
    order = np.random.default_rng(CONFIG["seed"]).permutation(len(y))
    lon, lat, y = lon[order], lat[order], y[order]
    return Day(km(lon, lat), y - mean, lon, lat, float(mean))


def inducing(count):
    """An even grid of `count` places over the box, with cells as square as possible."""
    if count == 0:
        return np.zeros((0, 2))
    shapes = [(a, count // a) for a in range(1, count + 1) if count % a == 0]
    across, up = min(
        shapes,
        key=lambda s: abs(np.log(WIDE * EAST_KM / s[0] / (HIGH * NORTH_KM / s[1]))),
    )
    lon, lat = (
        WEST + WIDE * (np.arange(across) + 0.5) / across,
        SOUTH + HIGH * (np.arange(up) + 0.5) / up,
    )
    return km(*np.meshgrid(lon, lat)).reshape(-1, 2)


def length(squared):
    """√s with a slope of zero at s = 0."""
    zero = squared <= 0
    return jnp.where(zero, 0.0, jnp.sqrt(jnp.where(zero, 1.0, squared)))


def kernel(s, a, b):
    """(A, 2), (B, 2) → (A, B): a Matérn-3/2 plume and Matérn-1/2 streaks."""
    gap = a[:, None] - b[None]
    r = jnp.sqrt(3.0) * length(jnp.sum(gap**2, -1)) / s["plume_reach"]
    q = length(
        (gap[..., 0] / s["streak_east"]) ** 2 + (gap[..., 1] / s["streak_north"]) ** 2
    )
    return s["plume"] ** 2 * (1 + r) * jnp.exp(-r) + s["streak"] ** 2 * jnp.exp(-q)


def patterns(s, Z, a):
    """U: how strongly the places `a` feel the M patterns."""
    if len(Z) == 0:
        return jnp.zeros((len(a), 0), a.dtype)
    L = jnp.linalg.cholesky(kernel(s, Z, Z) + 1e-8 * jnp.eye(len(Z), dtype=a.dtype))
    return solve_triangular(L, kernel(s, Z, a), lower=True).T


def left_over(s, U):
    """The variance that the patterns leave, without the noise."""
    return s["plume"] ** 2 + s["streak"] ** 2 - jnp.sum(U**2, -1)


@partial(jax.jit, static_argnames=("m", "earlier"))
def _choose(s, x, U, there, U_there, m, earlier):
    own = left_over(s, U) + s["noise"] ** 2

    def one(row):
        i, place, u = row
        r = kernel(s, place[None], x)[0] - U @ u
        likeness = jnp.abs(r) / jnp.sqrt(own)
        likeness = (
            jnp.where(jnp.arange(len(x)) < i, likeness, -1.0) if earlier else likeness
        )
        best, near = jax.lax.top_k(likeness, m)
        return jnp.where(best >= 0, near, -1)

    return jax.lax.map(one, (jnp.arange(len(there)), there, U_there), batch_size=BATCH)


def choose(s, Z, x, m, there=None):
    """The m readings that are most related in the remainder: earlier ones, or all of them for new places."""
    new = there is not None
    there = x if there is None else there
    if m == 0:
        return jnp.zeros((len(there), 0), int)
    # single precision is enough to pick, and twice as fast
    s, Z, x, there = jax.tree.map(
        lambda a: jnp.asarray(a, jnp.float32), (s, Z, x, there)
    )
    return _choose(s, x, patterns(s, Z, x), there, patterns(s, Z, there), m, not new)


def listen(s, x, U, near, there, U_there, own):
    """The weights of the neighbours of the places `there`, and the variance that they leave."""
    if near.shape[1] == 0:
        return jnp.zeros((len(there), 0)), own

    @jax.checkpoint
    def one(row):
        near, place, u, own = row
        known = near >= 0
        c = jnp.where(known, near, 0)
        table = (kernel(s, x[c], x[c]) - U[c] @ U[c].T) * (known[:, None] * known[None])
        table = table + jnp.diag(jnp.where(known, s["noise"] ** 2, 1.0))
        cross = (kernel(s, x[c], place[None])[:, 0] - U[c] @ u) * known
        weights = cho_solve((jnp.linalg.cholesky(table), True), cross)
        return weights, own - weights @ cross

    return jax.lax.map(one, (near, there, U_there, own), batch_size=BATCH)


def surprise(b, d, near, g):
    """D^(−1/2) (I − B) g for the columns of `g`."""
    heard = jnp.einsum("nm,nmp->np", b, jnp.where((near >= 0)[..., None], g[near], 0.0))
    return (g - heard) / jnp.sqrt(d)[:, None]


@jax.jit
def solve(s, Z, x, y, near):
    """The score, and what a prediction needs: U, L_C and the strengths â of the patterns."""
    U = patterns(s, Z, x)
    b, d = listen(s, x, U, near, x, U, left_over(s, U) + s["noise"] ** 2)
    both = surprise(b, d, near, jnp.concatenate([U, y[:, None]], 1))
    V, z = both[:, :-1], both[:, -1]
    L_C = jnp.linalg.cholesky(jnp.eye(len(Z)) + V.T @ V)
    seen = solve_triangular(L_C, V.T @ z, lower=True)
    logdet = jnp.sum(jnp.log(d)) + 2 * jnp.sum(jnp.log(jnp.diag(L_C)))
    score = -0.5 * (z @ z - seen @ seen + logdet + len(y) * jnp.log(2 * jnp.pi))
    return score, (U, L_C, solve_triangular(L_C.T, seen, lower=False))


@jax.jit
def _map(s, Z, x, y, U, L_C, strengths, near, there):
    u = patterns(s, Z, there)
    b, d = listen(s, x, U, near, there, u, left_over(s, u))
    left = y - U @ strengths
    mean = u @ strengths + jnp.sum(b * left[near], 1)
    h = u - jnp.einsum("nm,nmp->np", b, U[near])
    return mean, d + jnp.sum(solve_triangular(L_C, h.T, lower=True) ** 2, 0)


def predict(s, Z, m, x, y, there):
    """Mean and variance of the field at new places."""
    _, (U, L_C, strengths) = solve(s, Z, x, y, choose(s, Z, x, m))
    return tuple(
        np.asarray(part)
        for part in _map(
            s, Z, x, y, U, L_C, strengths, choose(s, Z, x, m, there), there
        )
    )


def fit(x, y, M, m, start=None, rounds=(8, 12, 40)):
    """The settings with the best score. The neighbours stay fixed in a round, and are chosen again between two."""
    Z, names = inducing(M), list(FIRST_GUESS)
    slopes = jax.jit(
        jax.value_and_grad(
            lambda p, near: (
                -solve(dict(zip(names, jnp.exp(p), strict=True)), Z, x, y, near)[0]
            )
        )
    )
    p, steps = np.log([(start or FIRST_GUESS)[name] for name in names]), 0
    for most in rounds:
        near = choose(dict(zip(names, np.exp(p), strict=True)), Z, x, m)
        found = minimize(
            lambda p, near=near: tuple(
                np.asarray(part, float) for part in slopes(p, near)
            ),
            p,
            jac=True,
            method="L-BFGS-B",
            options=dict(maxiter=most),
        )
        p, steps = found.x, steps + found.nfev
    s = dict(zip(names, np.exp(p).tolist(), strict=True))
    return s, float(solve(s, Z, x, y, choose(s, Z, x, m))[0]), steps

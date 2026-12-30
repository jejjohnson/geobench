"""The readings, the kernel, the exact GP, and the inducing places read in four ways.

Everything that goes through the places is `Q = U Uᵀ` with `U = K_XZ L_ZZ⁻ᵀ`, and `v = diag(K − Q)` is what they
can't see. The four scores differ in what they do with `v`. All of them are

    log 𝒩(y | 0, Q + D) − fine

    vfe      D = σ²         fine = Σ v / (2 σ²)                         Titsias (2009), a bound
    tight    D = σ²         fine = Σ log(1 + v / σ²) / 2                Titsias (2025), a bound that is never lower
    power    D = σ² + α v   fine = (1 − α) / (2 α) Σ log(1 + α v / σ²)  Bui et al. (2017); here α = 1/2
    fitc     D = σ² + v     fine = 0                                    Snelson and Ghahramani (2006), another model
"""

import datetime as dt
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import scipy.optimize as so
from jax.scipy.linalg import solve_triangular

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


jax.config.update("jax_enable_x64", True)

HERE = Path(__file__).parent
SEED = CONFIG["seed"]
WEST, SOUTH, MIDDLE = (
    CONFIG["west"],
    CONFIG["south"],
    CONFIG["middle"],
)  # degrees: the corner of the box, and the latitude where its width is right
DEGREE = 111.2  # km
DAYS = CONFIG["days"]  # length of a window
EVERY = CONFIG[
    "every"
]  # every third cell in both directions: 75 km, so that the readings hardly share an error
WINDOWS = tuple(dt.date(2024, m, d) for m, d in CONFIG["windows"])
MAIN = WINDOWS.index(dt.date(2024, 9, 2))  # the window of the page
WAYS = ("vfe", "tight", "power", "fitc")
GUESS = np.log(CONFIG["guess"])  # psu, km east, km north, days, psu


class Readings(NamedTuple):
    where: np.ndarray  # (N, 3): km east, km north, days since the start
    y: np.ndarray  # (N,), psu around the mean of its direction
    up: np.ndarray  # (N,), an ascending pass?
    salinity: np.ndarray  # (N,), psu
    claimed: np.ndarray  # (N,), the error that the product gives, psu
    row: np.ndarray
    column: np.ndarray


def flat(lon, lat):
    """Degrees to km east and north of the corner of the box."""
    return (lon - WEST) * DEGREE * np.cos(np.radians(MIDDLE)), (lat - SOUTH) * DEGREE


def read(first, days=DAYS, every=EVERY):
    """The readings of `days` days from the date `first`, of every `every`-th cell."""
    with np.load(HERE / "data/salinity.npz") as file:
        t = file["day"] - (first - dt.date(2024, 1, 1)).days
        keep = (
            (t >= 0)
            & (t < days)
            & (file["row"] % every == 0)
            & (file["column"] % every == 0)
        )
        part = {name: file[name][keep].astype(float) for name in file.files}
    up, s = part["up"].astype(bool), part["salinity"]
    # the two directions have their own level
    y = s - np.where(up, s[up].mean(), s[~up].mean())
    where = np.stack([*flat(part["lon"], part["lat"]), t[keep]], 1)
    return Readings(
        where,
        y,
        up,
        s,
        part["claimed"],
        part["row"].astype(int),
        part["column"].astype(int),
    )


def kernel(a, b, theta):
    """Matérn-3/2 with a reach of its own for east, north and time."""
    a, b = a / jnp.exp(theta[1:4]), b / jnp.exp(theta[1:4])
    squared = (a**2).sum(1)[:, None] + (b**2).sum(1)[None] - 2 * a @ b.T
    d = jnp.sqrt(3 * jnp.maximum(squared, 1e-12))
    return jnp.exp(2 * theta[0]) * (1 + d) * jnp.exp(-d)


def exact_factor(theta, x):
    return jnp.linalg.cholesky(
        kernel(x, x, theta) + jnp.exp(2 * theta[4]) * jnp.eye(len(x))
    )


def exact_score(theta, x, y):
    root = exact_factor(theta, x)
    a = solve_triangular(root, y, lower=True)
    return (
        -0.5 * (a @ a)
        - jnp.log(jnp.diag(root)).sum()
        - 0.5 * len(y) * jnp.log(2 * jnp.pi)
    )


@jax.jit
def exact_map(theta, x, y, new):
    """Mean and variance of the salinity at the new places."""
    root = exact_factor(theta, x)
    t = solve_triangular(root, kernel(x, new, theta), lower=True)
    return t.T @ solve_triangular(root, y, lower=True), jnp.exp(2 * theta[0]) - (
        t**2
    ).sum(0)


def patterns(theta, z, x):
    """`U` at the places `x`, and the variance `v` that the inducing places `z` can't see."""
    root = jnp.linalg.cholesky(
        kernel(z, z, theta) + 1e-6 * jnp.exp(2 * theta[0]) * jnp.eye(len(z))
    )
    u = solve_triangular(root, kernel(z, x, theta), lower=True).T
    return u, jnp.maximum(jnp.exp(2 * theta[0]) - (u**2).sum(1), 0.0)


def noise_and_fine(way, lost, noise2):
    if way == "vfe":
        return noise2 + 0 * lost, lost.sum() / (2 * noise2)
    if way == "tight":
        return noise2 + 0 * lost, 0.5 * jnp.log1p(lost / noise2).sum()
    if way == "power":
        return noise2 + 0.5 * lost, 0.5 * jnp.log1p(0.5 * lost / noise2).sum()
    if way == "fitc":
        return noise2 + lost, 0.0
    raise ValueError(way)


def small(way, theta, z, x, y):
    """The factor of `B = I + Uᵀ D⁻¹ U`, `L_B⁻¹ Uᵀ D⁻¹ y`, `D` and the fine."""
    u, lost = patterns(theta, z, x)
    noises, fine = noise_and_fine(way, lost, jnp.exp(2 * theta[4]))
    root = jnp.linalg.cholesky(jnp.eye(len(z)) + (u / noises[:, None]).T @ u)
    return root, solve_triangular(root, u.T @ (y / noises), lower=True), noises, fine


def score(theta, z, x, y, way):
    root, c, noises, fine = small(way, theta, z, x, y)
    fit = (y**2 / noises).sum() - c @ c
    logdet = 2 * jnp.log(jnp.diag(root)).sum() + jnp.log(noises).sum()
    return -0.5 * (fit + logdet + len(y) * jnp.log(2 * jnp.pi)) - fine


def sparse_map(theta, z, x, y, way, new):
    """Mean and variance of the salinity at the new places. What the places can't see is in the variance."""
    root, c, _, _ = small(way, theta, z, x, y)
    u, lost = patterns(theta, z, new)
    t = solve_triangular(root, u.T, lower=True)
    return t.T @ c, (t**2).sum(0) + lost


def spread(x, count, reach=np.exp(GUESS[1:4])):
    """Rows of `count` readings that keep their distance: always the one that is farthest from those before."""
    a = x / reach
    rows = [int(((a - a.mean(0)) ** 2).sum(1).argmin())]
    far = ((a - a[rows[0]]) ** 2).sum(1)
    while len(rows) < count:
        rows.append(int(far.argmax()))
        far = np.minimum(far, ((a - a[rows[-1]]) ** 2).sum(1))
    return np.array(rows)


def climb(f, start, *rest, steps=60, watch=None):
    """The highest point of `f(p, *rest)` that L-BFGS finds from `start`, its height, and the number of steps."""
    slope = jax.jit(jax.value_and_grad(lambda p: -f(p, *rest)))
    down = so.minimize(
        lambda p: [np.asarray(v, float) for v in slope(p)],
        start,
        jac=True,
        method="L-BFGS-B",
        callback=watch,
        options=dict(maxiter=steps, maxfun=2 * steps + 20),
    )
    return down.x, -float(down.fun), int(down.nit)


def named(theta):
    return dict(
        zip(
            ("size", "east", "north", "days", "noise"),
            np.exp(np.asarray(theta)[:5]).round(4).tolist(),
            strict=True,
        )
    )

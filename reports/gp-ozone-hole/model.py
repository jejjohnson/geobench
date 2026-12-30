"""The readings, the kernel, and a GP whose prior is made of a few patterns, added up orbit by orbit.

With `U` the patterns at the readings and `D` the diagonal of the errors, everything the readings say about the
patterns is in three sums, and each of them is a sum over the readings:

    S = Uᵀ D⁻¹ U,   s = Uᵀ D⁻¹ y,   and   N, log|D|, yᵀ D⁻¹ y

So they are added per orbit, and an orbit is hidden by leaving out its sums. The patterns are Nyström's,
`U = K_XZ L_ZZ⁻ᵀ`, or KISS-GP's, `U = W L_ZZ` with cubic weights `W` on a grid: there `Wᵀ D⁻¹ W` is sparse, and a
reading costs 16² additions instead of `M²`.
"""

from concurrent.futures import ThreadPoolExecutor
from functools import reduce
from operator import add
from pathlib import Path
from typing import NamedTuple

import numpy as np
import scipy.sparse as sp
from scipy.linalg import cholesky, solve_triangular

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


HERE = Path(__file__).parent
SEED = CONFIG["seed"]
EARTH = 6371.0
RIM = (
    2 * EARTH * np.sin(np.radians(45.0) / 2)
)  # 45° S on the flat map, km from the pole
HOLE = CONFIG["hole"]  # DU: below this it is the ozone hole
ORBITS = CONFIG["orbits"]
CELL, SIDE = (
    CONFIG["cell"],
    CONFIG["side"],
)  # the squares of the figures' maps: 4,900 km to each side of the pole
BLOCK = CONFIG["block"]


class Settings(NamedTuple):
    size: float  # DU
    reach: float  # km
    noise: float  # DU


GUESS = Settings(*CONFIG["guess"])


class Day(NamedTuple):
    where: np.ndarray  # (N, 2), km on the flat map
    ozone: np.ndarray  # (N,), DU
    orbit: np.ndarray  # (N,), 0 to 13


def flat(lat, lon):
    """Degrees to km on a flat map around the pole that keeps every area."""
    r, east = 2 * EARTH * np.sin(np.radians(90.0 + lat) / 2), np.radians(lon)
    return np.stack([r * np.sin(east), r * np.cos(east)], -1)


def read_day():
    with np.load(HERE / "data/ozone.npz") as file:
        return Day(
            flat(file["lat"].astype(float), file["lon"].astype(float)),
            file["ozone"].astype(float),
            file["orbit"].astype(int),
        )


def shape(d, reach):
    """Matérn-3/2."""
    a = np.sqrt(3) * d / reach
    return (1 + a) * np.exp(-a)


def kernel(a, b, s):
    square = (a**2).sum(1)[:, None] + (b**2).sum(1)[None] - 2 * a @ b.T
    return s.size**2 * shape(np.sqrt(np.maximum(square, 0)), s.reach)


# ---- the exact GP, for a few thousand readings


def exact(x, y, s, new=None):
    """The score, and at new places the mean and the variance of the field."""
    root = cholesky(kernel(x, x, s) + s.noise**2 * np.eye(len(y)), lower=True)
    white = solve_triangular(root, y, lower=True)
    score = (
        -0.5 * (white @ white + len(y) * np.log(2 * np.pi))
        - np.log(np.diag(root)).sum()
    )
    if new is None:
        return score
    cross = solve_triangular(root, kernel(x, new, s), lower=True)
    return score, cross.T @ white, s.size**2 - (cross**2).sum(0)


# ---- the two kinds of patterns


def spread(count):
    """About `count` places on a honeycomb that covers the map, and their distance in km."""
    a = np.sqrt(2 / np.sqrt(3) * np.pi * RIM**2 / count)
    n = int(2 * RIM / a) + 3
    i, j = np.mgrid[-n : n + 1, -n : n + 1]
    z = np.stack([a * (i + 0.5 * (j % 2)), a * np.sqrt(3) / 2 * j], -1).reshape(-1, 2)
    return z[np.hypot(*z.T) < RIM + 0.35 * a], a


class Table:
    """Patterns that are computed as a table, `at(x)` with one row per reading."""

    def add(self, x, y, weight):
        """`Uᵀ D⁻¹ U` and `Uᵀ D⁻¹ y`, a block of readings at a time."""
        S, b = 0.0, 0.0
        for i in range(0, len(y), BLOCK):
            part = slice(i, i + BLOCK)
            U = self.at(x[part]) * np.sqrt(weight[part])[:, None]
            S = S + U.T @ U
            b = b + U.T @ (y[part] * np.sqrt(weight[part]))
        return S, b


class Waves(Table):
    """Eight rings around the pole, with waves that go up to `waves` times around on them."""

    def __init__(self, waves, s):
        self.s, self.waves = s, waves

    def at(self, x):
        r, east = np.hypot(*x.T), np.arctan2(*x.T)
        centres = np.linspace(0, RIM, 8)
        ring = np.maximum(1 - np.abs(r[:, None] - centres) / centres[1], 0)
        # a wave has to vanish at the pole
        wavy = ring[:, 1:] * np.minimum(r / centres[1], 1)[:, None]
        turns = [
            f(w * east)[:, None]
            for w in range(1, self.waves + 1)
            for f in (np.cos, np.sin)
        ]
        return self.s.size * np.concatenate([ring] + [wavy * turn for turn in turns], 1)


class Nystrom(Table):
    """`U = K_XZ L_ZZ⁻ᵀ`, for places `Z` spread evenly over the map."""

    def __init__(self, count, s):
        self.s = s
        self.places, self.step = spread(count)
        self.root = cholesky(
            kernel(self.places, self.places, s)
            + 1e-7 * s.size**2 * np.eye(len(self.places)),
            lower=True,
        )

    def at(self, x):
        return solve_triangular(self.root, kernel(self.places, x, self.s), lower=True).T


def cubic(t):
    """Keys' cubic weights of the four closest grid points, for a reading `t` of a step after the second."""
    near = lambda d: 1.5 * d**3 - 2.5 * d**2 + 1
    far = lambda d: -0.5 * d**3 + 2.5 * d**2 - 4 * d + 2
    return np.stack([far(1 + t), near(t), near(1 - t), far(2 - t)], -1)


class Kiss:
    """`U = W L_ZZ`, with `W` the cubic weights on a square grid. Only grid points that a place on the map uses are kept."""

    def __init__(self, step, s):
        self.s, self.step = s, step
        self.low = -(np.ceil(RIM / step) + 2) * step
        self.n = round(-2 * self.low / step) + 1
        axis = self.low + step * np.arange(self.n)
        grid = np.stack(np.meshgrid(axis, axis), -1).reshape(-1, 2)
        # the 4 × 4 neighbours of a reading inside the rim are at most two steps away along each axis
        self.used = np.hypot(*np.maximum(np.abs(grid) - 2 * step, 0).T) < RIM
        self.places = grid[self.used]
        self.root = cholesky(
            kernel(self.places, self.places, s)
            + 1e-7 * s.size**2 * np.eye(len(self.places)),
            lower=True,
        )

    def weights(self, x):
        cell = np.floor((x - self.low) / self.step).astype(int)
        wx, wy = np.moveaxis(cubic((x - self.low) / self.step - cell), 1, 0)
        columns = (
            (cell[:, 1, None, None] + np.arange(-1, 3)[:, None]) * self.n
            + cell[:, 0, None, None]
            + np.arange(-1, 3)
        )
        W = sp.csr_matrix(
            (
                (wy[:, :, None] * wx[:, None, :]).ravel(),
                columns.ravel(),
                16 * np.arange(len(x) + 1),
            ),
            (len(x), self.n**2),
        )
        return W[:, self.used]

    def at(self, x):
        return self.weights(x) @ self.root

    def add(self, x, y, weight):
        """The sums on the grid, `Wᵀ D⁻¹ W` (sparse) and `Wᵀ D⁻¹ y`; `solve` turns them into the patterns' at the end."""
        S, b = sp.csr_matrix((len(self.places),) * 2), np.zeros(len(self.places))
        for i in range(0, len(y), BLOCK):
            part = slice(i, i + BLOCK)
            W = self.weights(x[part])
            S = S + W.T @ W.multiply(weight[part][:, None]).tocsr()
            b += W.T @ (y[part] * weight[part])
        return S, b


class Sums(NamedTuple):
    S: np.ndarray
    b: np.ndarray
    count: int
    logdet: float  # log|D|
    square: float  # yᵀ D⁻¹ y

    def __add__(self, other):
        return Sums(*(a + b for a, b in zip(self, other, strict=True)))


def add_up(patterns, x, y, weight):
    return Sums(
        *patterns.add(x, y, weight),
        len(y),
        -np.log(weight).sum(),
        (y**2 * weight).sum(),
    )


def add_orbits(patterns, day, y, weight):
    """The sums of each orbit, four at a time. Run with one BLAS thread a process."""

    def one(orbit):
        rows = day.orbit == orbit
        return add_up(patterns, day.where[rows], y[rows], weight[rows])

    with ThreadPoolExecutor(4) as pool:
        return list(pool.map(one, range(ORBITS)))


def total(orbits):
    return reduce(add, orbits)


class Posterior(NamedTuple):
    """`B = L_B L_Bᵀ = I + Uᵀ D⁻¹ U` and `c = L_B⁻¹ Uᵀ D⁻¹ y`."""

    patterns: Table | Kiss
    root: np.ndarray
    c: np.ndarray
    score: float

    def predict(self, new):
        """The mean, the variance, and the variance that the simpler prior has forgotten."""
        U = self.patterns.at(new)
        t = solve_triangular(self.root, U.T, lower=True)
        return t.T @ self.c, (t**2).sum(0), self.patterns.s.size**2 - (U**2).sum(1)

    def draw(self, new, count, rng):
        """`count` samples of the field: `U w` with `w = L_B⁻ᵀ (c + z)`, one a column."""
        z = rng.standard_normal((len(self.c), count))
        return self.patterns.at(new) @ solve_triangular(
            self.root, self.c[:, None] + z, lower=True, trans="T"
        )


def solve(patterns, sums):
    S, b = sums.S, sums.b
    if sp.issparse(S):
        S, b = patterns.root.T @ (S @ patterns.root), patterns.root.T @ b
    root = cholesky(np.eye(len(b)) + S, lower=True)
    c = solve_triangular(root, b, lower=True)
    score = (
        -0.5 * (sums.square - c @ c + sums.logdet + sums.count * np.log(2 * np.pi))
        - np.log(np.diag(root)).sum()
    )
    return Posterior(patterns, root, c, score)


# ---- the errors


def crowd(where, orbit, cell):
    """How many readings of the same orbit share the square of `cell` km with each reading, itself included."""
    column, row = (np.floor(where / cell).astype(int) + 100).T
    square = (orbit * 200 + row) * 200 + column
    return np.bincount(square)[square]


def map_places(step):
    """The centres of the squares of `step` km inside the map."""
    axis = np.arange(-np.ceil(RIM / step) * step + step / 2, RIM, step)
    grid = np.stack(np.meshgrid(axis, axis), -1).reshape(-1, 2)
    return grid[np.hypot(*grid.T) < RIM]


def raster(where, values):
    """The number of values and their mean in each square of the figures' maps, south row first."""
    column, row = np.floor(where / CELL).astype(int).T + SIDE // 2
    count = np.bincount(row * SIDE + column, minlength=SIDE**2)
    return count, np.bincount(
        row * SIDE + column, values, minlength=SIDE**2
    ) / np.maximum(count, 1)


def centres():
    """The centres of these squares, and which of them are on the map."""
    axis = CELL * (np.arange(SIDE) - SIDE / 2 + 0.5)
    grid = np.stack(np.meshgrid(axis, axis), -1).reshape(-1, 2)
    return grid, np.hypot(*grid.T) < RIM

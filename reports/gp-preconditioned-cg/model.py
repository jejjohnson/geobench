"""The readings, the kernel and a GP that is solved from products only.

The covariance is a sum of three parts, with `m` the Matérn-3/2 shape, `d` the straight distance through the Earth
in km and `Δt` the days between two readings:

    rhythm    σ_s² m(d / ℓ_s) exp(−2 sin²(π Δt / year))
    weather   σ_w² m(d / ℓ_w) m(Δt / τ_w)
    detail    σ_d² m(d / ℓ_d) m(Δt / τ_d)

A table of all 55,456 readings has 24.6 GB, so `times_readings` computes tiles of 512 x 512, multiplies and forgets
them. Start with one BLAS thread: the tiles run on all cores.
"""

import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import NamedTuple

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


HERE = Path(__file__).resolve().parent
EARTH, YEAR, BLOCK = 6371.0, 365.25, CONFIG["block"]
SEED = CONFIG["seed"]
TINY = CONFIG[
    "tiny"
]  # exp(−80) is zero for us, and smaller numbers make a processor slow


class Settings(NamedTuple):
    """Sizes and noise in µatm, reaches in km, the memory in days."""

    size_s: float
    far_s: float
    size_w: float
    far_w: float
    long_w: float
    size_d: float
    far_d: float
    long_d: float
    noise: float

    @property
    def passing(self):
        """Size, reach and memory of the weather and of the detail."""
        return (self.size_w, self.far_w, self.long_w), (
            self.size_d,
            self.far_d,
            self.long_d,
        )

    @property
    def variance(self):
        return self.size_s**2 + self.size_w**2 + self.size_d**2


FIRST_GUESS = Settings(*CONFIG["first_guess"])


def places(lon, lat, day):
    """(N,) three times → (N, 4): km from the centre of the Earth, and days from 1 January 2015."""
    east, north = np.radians(lon), np.radians(lat)
    return np.stack(
        [
            EARTH * np.cos(north) * np.cos(east),
            EARTH * np.cos(north) * np.sin(east),
            EARTH * np.sin(north),
            day,
        ],
        1,
    )


class Ships(NamedTuple):
    lon: np.ndarray
    lat: np.ndarray
    day: np.ndarray
    year: np.ndarray
    month: np.ndarray
    cruise: np.ndarray
    co2: np.ndarray

    @property
    def where(self):
        return places(self.lon, self.lat, self.day)

    def pick(self, rows):
        return Ships(*(part[rows] for part in self))


def ships():
    with np.load(HERE / "data/hourly.npz") as file:
        return Ships(*(file[name] for name in Ships._fields))


def trend(sea):
    """Rate (µatm per year) and level (µatm on 1 January 2015) by least squares."""
    return np.polyfit(sea.day / YEAR, sea.co2, 1)


def around(sea, line):
    return sea.co2 - np.polyval(line, sea.day / YEAR)


def hidden_cruises(sea):
    """Every tenth cruise, in the order in which they left: true for its readings."""
    ids = np.unique(sea.cruise)
    leaves = np.minimum.reduceat(
        sea.day[np.argsort(sea.cruise, kind="stable")],
        np.r_[0, np.cumsum(np.bincount(sea.cruise))[:-1]],
    )
    return np.isin(sea.cruise, ids[np.argsort(leaves, kind="stable")][4::10])


def kernel(one, two, s):
    """(N, 4), (M, 4) → (N, M). Uses exp(−2 sin²(π Δt / T)) = exp(cos(2π Δt / T) − 1)."""
    square = (
        (one[:, :3] ** 2).sum(1)[:, None]
        + (two[:, :3] ** 2).sum(1)
        - 2 * one[:, :3] @ two[:, :3].T
    )
    far = np.sqrt(3 * np.maximum(square, 0))
    turn = [
        np.stack(
            [np.cos(2 * np.pi * x[:, 3] / YEAR), np.sin(2 * np.pi * x[:, 3] / YEAR)], 1
        )
        for x in (one, two)
    ]
    late = np.sqrt(3) * np.abs(one[:, 3, None] - two[:, 3])
    a = far / s.far_s
    out = s.size_s**2 * (1 + a) * np.exp(turn[0] @ turn[1].T - 1 - a)
    for size, reach, memory in s.passing:
        b, c = far / reach, late / memory
        out += size**2 * (1 + b) * (1 + c) * np.exp(np.maximum(-b - c, TINY))
    return out


POOL = ThreadPoolExecutor(os.cpu_count())
SINGLE = np.float32


def columns(x):
    """(N, 4) → (6, N) in single precision: km, day, and the cosine and sine of the day in its year."""
    angle = 2 * np.pi * x[:, 3] / YEAR
    return np.concatenate([x.T, [np.cos(angle), np.sin(angle)]]).astype(SINGLE)


def tile(one, two, s):
    """`kernel` for two short lists of `columns`, without a new table for each operation."""
    far = np.subtract.outer(one[0], two[0]) ** 2
    for k in (1, 2):
        step = np.subtract.outer(one[k], two[k])
        far += step * step
    np.sqrt(far, out=far)
    season = np.outer(one[4], two[4])
    season += np.outer(one[5], two[5])
    a = far * SINGLE(3**0.5 / s.far_s)
    season -= a
    season -= 1
    np.exp(season, out=season)
    a += 1
    season *= a
    season *= SINGLE(s.size_s**2)
    far *= SINGLE(3**0.5)
    late = np.abs(np.subtract.outer(one[3], two[3]))
    late *= SINGLE(3**0.5)
    for size, reach, memory in s.passing:
        b, c = far * SINGLE(1 / reach), late * SINGLE(1 / memory)
        part = np.exp(np.maximum(-b - c, SINGLE(TINY)))
        b += 1
        c += 1
        part *= b
        part *= c
        part *= SINGLE(size**2)
        season += part
    return season


def times_kernel(one, two, s, vectors):
    """`K(one, two) @ vectors`, tile by tile in single precision: (M, V) → (N, V)."""
    P, Q, v = columns(one), columns(two), vectors.astype(SINGLE)

    def rows(i):
        out = np.zeros((len(P[0, i : i + BLOCK]), v.shape[1]), SINGLE)
        for j in range(0, len(two), BLOCK):
            out += tile(P[:, i : i + BLOCK], Q[:, j : j + BLOCK], s) @ v[j : j + BLOCK]
        return out

    return np.concatenate(list(POOL.map(rows, range(0, len(one), BLOCK)))).astype(float)


def times_readings(where, s, vectors):
    """`A @ vectors` with `A = K + σ² I`. Each tile serves twice, since `K` is symmetric."""
    P, v, starts = columns(where), vectors.astype(SINGLE), range(0, len(where), BLOCK)
    pairs = [(i, j) for i in starts for j in starts if j >= i]

    def part(worker):
        out = np.zeros_like(v)
        for i, j in pairs[worker :: os.cpu_count()]:
            block = tile(P[:, i : i + BLOCK], P[:, j : j + BLOCK], s)
            out[i : i + BLOCK] += block @ v[j : j + BLOCK]
            if j > i:
                out[j : j + BLOCK] += block.T @ v[i : i + BLOCK]
        return out

    return (
        sum(POOL.map(part, range(os.cpu_count()))).astype(float) + s.noise**2 * vectors
    )


def by_rows(matrix, vector):
    """`matrix @ vector` on all cores. `matrix` has its rows next to each other in memory."""
    return np.concatenate(
        list(
            POOL.map(lambda rows: rows @ vector, np.array_split(matrix, os.cpu_count()))
        )
    )


def by_columns(matrix, vectors):
    """`matrixᵀ @ vectors` on all cores."""
    pairs = zip(
        np.array_split(matrix, os.cpu_count()),
        np.array_split(vectors, os.cpu_count()),
        strict=True,
    )
    return sum(POOL.map(lambda pair: pair[0].T @ pair[1], pairs))


class Ready(NamedTuple):
    """The preconditioner `P = L Lᵀ + σ² I`: `L`, the readings it is made from, and the factor of `σ² I + LᵀL`."""

    factor: np.ndarray
    pivots: np.ndarray
    small: tuple
    noise: float

    def solve(self, r):
        if not self.factor.shape[1]:
            return r / self.noise**2
        return (
            r - by_rows(self.factor, cho_solve(self.small, by_columns(self.factor, r)))
        ) / self.noise**2

    def logdet(self):
        N, rank = self.factor.shape
        return 2 * (N - rank) * np.log(self.noise) + (
            2 * np.log(np.diag(self.small[0])).sum() if rank else 0
        )


def prepare(where, s, rank):
    """The pivoted Cholesky factor of the kernel, stopped after `rank` columns."""
    factor, left, pivots = (
        np.zeros((len(where), rank)),
        np.full(len(where), s.variance),
        [],
    )
    for k in range(rank):
        p = int(left.argmax())
        factor[:, k] = (
            kernel(where, where[p : p + 1], s)[:, 0]
            - by_rows(factor[:, :k], factor[p, :k])
        ) / np.sqrt(left[p])
        left = np.maximum(left - factor[:, k] ** 2, 0)
        pivots.append(p)
    return ready_with(factor, np.array(pivots, int), s, rank)


def ready_with(factor, pivots, s, rank):
    """The preconditioner from the first `rank` columns."""
    factor = np.ascontiguousarray(factor[:, :rank])
    small = (
        cho_factor(s.noise**2 * np.eye(rank) + by_columns(factor, factor), lower=True)
        if rank
        else None
    )
    return Ready(factor, pivots[:rank], small, s.noise)


def solve_all(where, y, s, rank, tolerance, watch=None):
    """`solve` from products only: the weights and the residuals after each step."""
    start = time.perf_counter()
    ready = prepare(where, s, rank)
    print("prepared after", round(time.perf_counter() - start), "s", flush=True)

    def tell(v, left):
        if watch:
            watch(v, left)
        print(
            f"{time.perf_counter() - start:.0f} s, residual {left[0]:.1e}, largest {left.max():.1e}",
            flush=True,
        )

    return solve(lambda q: times_readings(where, s, q), ready, y, tolerance, watch=tell)


def solve(product, ready, y, tolerance, most=1000, watch=None):
    """Preconditioned conjugate gradients for the columns of `y`, each until its residual is below `tolerance`
    of its length. Returns the weights and the residuals after each step, (steps + 1, V)."""
    y = y.reshape(len(y), -1)
    v, r, length = np.zeros_like(y), y.copy(), np.linalg.norm(y, axis=0)
    q = ready.solve(r)
    s, rq, left = q.copy(), (r * q).sum(0), [np.ones(y.shape[1])]
    while left[-1].max() > tolerance and len(left) <= most:
        w = product(s)
        a = rq / (s * w).sum(0)
        v += a * s
        r -= a * w
        q = ready.solve(r)
        new = (r * q).sum(0)
        s, rq = q + (new / rq) * s, new
        left.append(np.linalg.norm(r, axis=0) / length)
        if watch:
            watch(v, left[-1])
    return v, np.array(left)

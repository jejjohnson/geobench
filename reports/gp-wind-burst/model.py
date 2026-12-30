"""The readings, the prior of the wind, the instrument that sees only a speed, and the two ways to make it linear.

The wind at a place and time is a vector (east, north) in m/s. Each component is a constant plus a Matérn-3/2 field over
km to the east, km to the north and hours, plus a second, smaller one for squalls that live for about an hour. A reading of an altimeter is
the mean of the speeds in `PIECES` pieces of 50 km, so it depends on 2 · PIECES hidden numbers.
"""

from itertools import product
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.linalg import cho_solve, solve_triangular

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


jax.config.update("jax_enable_x64", True)

HERE = Path(__file__).parent
SEED = CONFIG["seed"]
DEGREE = 111.2  # km. The box is within 12.5° of the equator, so we don't correct for the latitude (2 % at most)
PIECES = CONFIG["pieces"]  # in one reading
PIECE = CONFIG["piece"]  # degrees along the track, 50 km
START = CONFIG["start"]  # hours since 25 September: the map begins on 5 October
END = START + CONFIG["length"]
# a buoy measures at 4 m, and the satellites speak of 10 m: a logarithmic profile over a sea with a roughness of 0.15 mm
RISE = np.log(10 / 1.5e-4) / np.log(4 / 1.5e-4)


class Readings(NamedTuple):
    """Altimeters: the mean speed of each 200 km of track, and where its pieces are."""

    where: np.ndarray  # (N, PIECES, 3): km east, km north, hours
    speed: np.ndarray  # (N,), m/s
    satellite: np.ndarray  # (N,)
    track: np.ndarray  # (N,), the number of the crossing


def load(name):
    with np.load(HERE / f"data/{name}.npz") as file:
        return {k: file[k] if k == "names" else file[k].astype(float) for k in file}


def flat(lat, lon, hour):
    return np.stack(
        [
            (np.asarray(lon) - 185.0) * DEGREE,
            np.asarray(lat) * DEGREE,
            np.asarray(hour),
        ],
        -1,
    )


def altimeters(start, end):
    """Cut each crossing of the box into readings of four pieces. A piece needs five of its seven seconds."""
    s = load("speeds")
    keep = (s["hour"] >= start) & (s["hour"] < end)
    s = {k: v[keep] for k, v in s.items() if k != "names"}
    order = np.lexsort((s["hour"], s["satellite"]))
    s = {k: v[order] for k, v in s.items()}
    new = (np.diff(s["satellite"], prepend=-1) != 0) | (
        np.diff(s["hour"], prepend=-1e9) > 0.2
    )
    crossing = np.cumsum(new) - 1
    begin = s["hour"][np.flatnonzero(new)][crossing]
    # 7 km of track in a second
    piece = np.floor((s["hour"] - begin) * 3600 / 7.4).astype(int)
    name = crossing * 1000 + piece
    ids, back, many = np.unique(name, return_inverse=True, return_counts=True)
    mean = {
        k: np.bincount(back, s[k]) / many
        for k in ("lat", "lon", "hour", "speed", "satellite")
    }
    at = {i: j for j, i in enumerate(ids) if many[j] >= 5}
    rows = []
    for group in np.unique(ids // PIECES):
        found = [at.get(PIECES * group + k) for k in range(PIECES)]
        if None not in found:
            rows.append(found)
    rows = np.array(rows)
    where = flat(mean["lat"], mean["lon"], mean["hour"])[rows]
    return Readings(
        where,
        mean["speed"][rows].mean(1),
        mean["satellite"][rows[:, 0]].astype(int),
        ids[rows[:, 0]] // 1000,
    )


def buoys(start, end):
    """(B, 3) places and (B, 2) daily means of the wind at 10 m, and the station."""
    b = load("buoys")
    keep = (b["hour"] >= start) & (b["hour"] < end)
    return (
        flat(b["lat"], b["lon"], b["hour"])[keep],
        RISE * np.stack([b["east"], b["north"]], 1)[keep],
        b["station"][keep].astype(int),
    )


def scatterometer(start, end):
    a = load("scatterometer")
    keep = (a["hour"] >= start) & (a["hour"] < end)
    return (
        flat(a["lat"], a["lon"], a["hour"])[keep],
        np.stack([a["east"], a["north"]], 1)[keep],
        a["instrument"][keep].astype(int),
    )


# ---- the prior. For each component: size, reach to the east, to the north, in time, mean; squalls: size, reach, time
def matern(p, a, b):
    """(..., n, 3), (..., m, 3) to (..., n, m)."""
    a, b = a / p[1:4], b / p[1:4]
    square = (
        (a**2).sum(-1)[..., :, None]
        + (b**2).sum(-1)[..., None, :]
        - 2 * a @ jnp.swapaxes(b, -1, -2)
    )
    r = jnp.sqrt(3 * jnp.maximum(square, 1e-14))
    return p[0] ** 2 * (1 + r) * jnp.exp(-r)


class Field(NamedTuple):
    """What the buoys say about the wind: a Gaussian process again."""

    p: jnp.ndarray  # (2, 8)
    where: jnp.ndarray  # (B, 3)
    root: jnp.ndarray  # (2, B, B)
    weight: jnp.ndarray  # (2, B)

    def mean(self, x):
        return jnp.stack(
            [
                self.p[c, 4] + matern(self.p[c], x, self.where) @ self.weight[c]
                for c in range(2)
            ],
            -1,
        )

    def cov(self, a, b):
        """(2, n, m), without the squalls."""
        out = []
        for c in range(2):
            left, right = (
                solve_triangular(
                    self.root[c], matern(self.p[c], self.where, x), lower=True
                )
                for x in (a, b)
            )
            out.append(matern(self.p[c], a, b) - left.T @ right)
        return jnp.stack(out)


def ask_buoys(p, where, wind, noise):
    """Two exact regressions. `noise`: the error of a buoy, (2,), m/s."""
    p, where, wind = jnp.asarray(p), jnp.asarray(where), jnp.asarray(wind)
    root = jnp.stack(
        [
            jnp.linalg.cholesky(
                matern(p[c], where, where) + noise[c] ** 2 * jnp.eye(len(where))
            )
            for c in range(2)
        ]
    )
    weight = jnp.stack(
        [cho_solve((root[c], True), wind[:, c] - p[c, 4]) for c in range(2)]
    )
    return Field(p, where, root, weight)


# ---- expectations under a Gaussian: points and weights for N(0, I) in D dimensions
def hermite(D, order):
    x, w = np.polynomial.hermite_e.hermegauss(order)
    w = w / w.sum()
    return np.array(list(product(x, repeat=D))), np.array(
        [np.prod(c) for c in product(w, repeat=D)]
    )


def cubature(D):
    return np.sqrt(D) * np.concatenate([np.eye(D), -np.eye(D)]), np.full(2 * D, 0.5 / D)


def unscented(D):
    """The common choice with n + λ = 3, so that a coordinate alone has the right fourth moment."""
    points = np.sqrt(3) * np.concatenate([np.zeros((1, D)), np.eye(D), -np.eye(D)])
    return points, np.r_[1 - D / 3, np.full(2 * D, 1 / 6)]


def fifth(D):
    """McNamee and Stenger: exact up to degree 5, on 2 D² + 1 points."""
    pairs = [
        (i, j, a, b)
        for i in range(D)
        for j in range(i)
        for a in (1, -1)
        for b in (1, -1)
    ]
    two = np.zeros((len(pairs), D))
    for k, (i, j, a, b) in enumerate(pairs):
        two[k, i], two[k, j] = a, b
    points = np.sqrt(3) * np.concatenate([np.zeros((1, D)), np.eye(D), -np.eye(D), two])
    return points, np.r_[
        1 + (D * D - 7 * D) / 18,
        np.full(2 * D, (4 - D) / 18),
        np.full(len(pairs), 1 / 36),
    ]


# ---- the instrument
def speed(w):
    """(..., PIECES, 2) to (...): the mean of the speeds."""
    return jnp.sqrt((w**2).sum(-1) + 1e-12).mean(-1)


def by_points(rule, mean, cov):
    """Statistical linear regression of the speed on the vector. mean (D,), cov (D, D) → A (D,), b, extra variance."""
    points, weights = (jnp.asarray(v) for v in rule)
    root = jnp.linalg.cholesky(cov + 1e-9 * jnp.eye(len(cov)))
    seen = speed((mean + points @ root.T).reshape(len(points), -1, 2))
    middle = weights @ seen
    # Cov(ξ, h) = Σ w ξ (h − h̄), and A = Lᵀ⁻¹ of it
    with_xi = points.T @ (weights * (seen - middle))
    A = solve_triangular(root.T, with_xi, lower=False)
    extra = weights @ (seen - middle) ** 2 - with_xi @ with_xi
    return A, middle - A @ mean, jnp.maximum(extra, 0.0)


def by_slope(mean, cov):
    """The first two terms of a Taylor series at the mean, without any extra variance."""
    w = mean.reshape(-1, 2)
    A = (w / jnp.sqrt((w**2).sum(1, keepdims=True) + 1e-12) / len(w)).ravel()
    return A, speed(w) - A @ mean, 0.0


# ---- the sites, and the regression on them
class Prior(NamedTuple):
    """The wind in the pieces of all readings, before the speeds are used."""

    where: jnp.ndarray  # (N · PIECES, 3)
    mean: jnp.ndarray  # (N, PIECES, 2)
    cov: tuple  # two tables of (N · PIECES, N · PIECES), one for each component


class Sites(NamedTuple):
    """y ≈ A · w + b + noise: one linear reading for each speed."""

    A: jnp.ndarray  # (N, PIECES, 2)
    b: jnp.ndarray  # (N,)
    var: (
        jnp.ndarray
    )  # (N,), the made-up variance ṽ: that of the instrument and the extra one


class Belief(NamedTuple):
    where: jnp.ndarray  # (N · PIECES, 3)
    sites: Sites
    root: jnp.ndarray  # (N, N), the factor of A K Aᵀ + diag(ṽ)
    weight: jnp.ndarray  # (N,)


def squalls(p, a, b):
    """The small and short part of the prior. Nobody else sees the same squall, so we only need it between the pieces."""
    return matern(jnp.stack([p[5], p[6], p[6], p[7]]), a, b)


def prior_of(field, where):
    """`field` at the pieces, plus the squalls."""
    x = jnp.asarray(where).reshape(-1, 3)
    cov = field.cov(x, x)
    return Prior(
        x,
        field.mean(x).reshape(*where.shape[:2], 2),
        tuple(cov[c] + squalls(field.p[c], x, x) for c in range(2)),
    )


def blocks(prior):
    """The prior covariance of the 2 · PIECES numbers behind each reading, ordered as (piece, component)."""
    N, K = prior.mean.shape[:2]
    out = jnp.zeros((N, K, 2, K, 2))
    own = jnp.arange(N * K).reshape(N, K)
    for c in range(2):
        out = out.at[:, :, c, :, c].set(prior.cov[c][own[:, :, None], own[:, None, :]])
    return out.reshape(N, 2 * K, 2 * K)


@jax.jit
def through(A, table):
    """Rows of a table over all pieces to one row for each reading: (N, PIECES) and (N · PIECES, m) to (N, m)."""
    return (A[..., None] * table.reshape(*A.shape, -1)).sum(1)


@jax.jit
def regress(prior, sites, y):
    """GP regression on the sites. Also what each reading's own 2 · PIECES numbers look like afterwards."""
    N, K = prior.mean.shape[:2]
    half = [
        through(sites.A[..., c], prior.cov[c]) for c in range(2)
    ]  # Cov(reading, piece)
    whole = sum(through(sites.A[..., c], half[c].T).T for c in range(2))
    root = jnp.linalg.cholesky(whole + jnp.diag(sites.var))
    left = y - (sites.A * prior.mean).sum((1, 2)) - sites.b
    weight = cho_solve((root, True), left)
    mean = prior.mean + jnp.stack([h.T @ weight for h in half], -1).reshape(N, K, 2)
    V = jnp.stack([solve_triangular(root, h, lower=True) for h in half], -1).reshape(
        N, N, 2 * K
    )
    cov = blocks(prior) - jnp.einsum("inj,ink->njk", V, V)
    log_p = (
        -0.5 * left @ weight
        - jnp.log(jnp.diag(root)).sum()
        - 0.5 * N * jnp.log(2 * jnp.pi)
    )
    return Belief(prior.where, sites, root, weight), mean, cov, log_p


def choose(how, noise, mean, cov):
    """Sites from the present belief: `how` is a rule of points, or "slope"."""
    N, K = mean.shape[:2]
    one = by_slope if how == "slope" else lambda m, S: by_points(how, m, S)
    A, b, extra = jax.vmap(one)(mean.reshape(N, -1), cov)
    return Sites(A.reshape(N, K, 2), b, noise**2 + extra)


def recipe(prior, y, noise, how, rounds):
    """Linearise where we believe the wind to be, solve, and repeat. The first round starts from the buoys.

    Later rounds go half of the way, measured in 1/ṽ, so that a site with a large variance counts little.
    """
    y, mean, cov = jnp.asarray(y), prior.mean, blocks(prior)
    one, moved = jax.jit(lambda m, S: choose(how, noise, m, S)), []
    sites = one(mean, cov)
    for k in range(rounds):
        if k:
            fresh = one(mean, cov)
            old, now = 0.5 / sites.var, 0.5 / fresh.var
            blend = lambda a, b: ((a.T * old + b.T * now) / (old + now)).T
            sites = Sites(
                blend(sites.A, fresh.A), blend(sites.b, fresh.b), 1 / (old + now)
            )
        before = mean
        belief, mean, cov, _ = regress(prior, sites, y)
        moved.append(float(jnp.sqrt(((mean - before) ** 2).mean())))
    return belief, mean, cov, moved


def elsewhere(field, belief, new, batch=4000):
    """The smooth field at new places: means (M, 2) and covariances (M, 2, 2)."""
    x, A = belief.where, belief.sites.A

    @jax.jit
    def some(z):
        half = [through(A[..., c], field.cov(x, z)[c]) for c in range(2)]
        V = jnp.stack([solve_triangular(belief.root, h, lower=True) for h in half], -1)
        mean = field.mean(z) + jnp.stack([h.T @ belief.weight for h in half], -1)
        own = jax.vmap(lambda one: field.cov(one[None], one[None])[:, 0, 0])(z)
        return mean, jax.vmap(jnp.diag)(own) - jnp.einsum("inj,ink->njk", V, V)

    parts = [some(jnp.asarray(new[i : i + batch])) for i in range(0, len(new), batch)]
    return tuple(np.concatenate([np.asarray(p[k]) for p in parts]) for k in range(2))


def settings():
    import json

    s = json.loads((HERE / "fits/settings.json").read_text())
    return np.array([s["east"], s["north"]]), np.array(s["buoy"]), s["speed"]

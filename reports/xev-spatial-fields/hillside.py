"""The model of tutorial 13.7: the numbers of a gauge as fields, as in `fields.py`, with the way the land rises in the location.

    log μ(s) = what `fields.py` has + w(s) · ∇h(s),

with ∇h the rise of a hillside of some width (m per km) and w a *rain wind*. It is nowhere, the same everywhere (features), or a field with an own lengthscale. The other way to know the wind is to ask a reanalysis, and then w · ∇h is one more feature, a speed of lift.
"""

from concurrent.futures import ThreadPoolExecutor
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from fields import CONFIG as FIELDS, HERE, TINY, Sheet, Votes, ball, between, dials, half, matern, moments, sheet
from fit_covariates import design, features
from jax.scipy.linalg import cho_solve, solve_triangular
from rain import gauges, stations, votes_of
from scipy.optimize import minimize
from scipy.stats import multivariate_t, norm

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
LAND = ("height", "valley", "sea", "trees")  # those of tutorial 13.4


class Places(NamedTuple):
    """Where places are, what the land is like there, and which way it rises."""

    X: jax.Array  # (place, 3), km
    F: jax.Array  # (place, feature)
    rise: jax.Array  # (place, 2): to the east and to the north, in units of `CONFIG["rise"]`

    def at(self, some):
        return Places(self.X[some], self.F[some], self.rise[some])


class Model(NamedTuple):
    sheet: Sheet
    gust: float  # the size of the half-normal prior of a rain wind that is a field, 0 without one


def model(extra=0, own=False):
    """The fields of 13.4 and `extra` features more in the location, with or without a rain wind for each place."""
    a, b = CONFIG["reach"]
    n = len(LAND)
    reach = [[a] * n + [CONFIG["gust"]] * extra, [b] * n + [0.0] * extra, [0.0] * (n + extra)]
    return Model(sheet("rain", [1, 1, 1], reach), CONFIG["gust"] if own else 0.0)


def wind_dials(t):
    """The size and the lengthscale of the rain wind, from the two dials after those of the fields."""
    mid, wide = FIELDS["length"]
    return half(t[-2], CONFIG["gust"]), jnp.exp(mid + wide * t[-1])


def number_of_dials(m):
    return 3 * len(m.sheet.centre) + 2 * (m.gust > 0)


def wind_kernel(t, X, Z):
    """The covariance of each part of the rain wind, east or north, at X with the same part at Z."""
    size, length = wind_dials(t)
    return matern(size, length, X, Z) + CONFIG["gust"] ** 2


def covariance(t, m, P, Q):
    """The covariance of the numbers at the places P with those at Q, without the own bits: (number, p, q)."""
    size, length, _ = dials(t[: 3 * len(m.sheet.centre)], m.sheet)
    K = between(m.sheet, size, length, P.X, Q.X, P.F, Q.F)
    if m.gust:
        K = K.at[0].add(wind_kernel(t, P.X, Q.X) * (P.rise @ Q.rise.T))
    return K


@partial(jax.jit, static_argnames="gust")
def solve(t, sheet, gust, P, votes):
    """How well the dials explain the votes in nats, and what each vote pulls: (evidence, root, pull)."""
    m = Model(sheet, gust)
    n, q = votes.h.shape
    own = dials(t[: 3 * q], sheet)[2]
    K = covariance(t, m, P, P) + (own**2 + TINY)[:, None, None] * jnp.eye(n)
    A = votes.A
    B = jnp.einsum("iab,aij,jac->ibjc", A, K, A).reshape(n * q, n * q)
    L = jnp.linalg.cholesky(B + jnp.eye(n * q))
    h = votes.h - jnp.einsum("iab,icb,c->ia", A, A, sheet.centre)
    Kh = jnp.einsum("aij,ja->ia", K, h)
    u = cho_solve((L, True), jnp.einsum("iab,ia->ib", A, Kh).ravel())
    AKh = jnp.einsum("iab,ia->ib", A, Kh).ravel()
    fits = 0.5 * (h * Kh).sum() - 0.5 * AKh @ u - jnp.log(jnp.diag(L)).sum()
    return fits, L, h - jnp.einsum("iab,ib->ia", A, u.reshape(n, q))


@partial(jax.jit, static_argnames="gust")
def foretell(t, sheet, gust, P, votes, Z):
    """The numbers at new places, own bits included: the middles (place, number) and the covariance of the numbers of each place; and the evidence."""
    m = Model(sheet, gust)
    fits, L, pull = solve(t, sheet, gust, P, votes)
    n, q = votes.h.shape
    C = covariance(t, m, Z, P)
    own = dials(t[: 3 * q], sheet)[2]
    middle = sheet.centre + jnp.einsum("kzx,xk->zk", C, pull)
    CA = jnp.einsum("kzx,xkb->zkxb", C, votes.A).reshape(len(Z.X) * q, n * q)
    seen = solve_triangular(L, CA.T, lower=True).reshape(n * q, len(Z.X), q)
    prior = jax.vmap(lambda x, f, r: covariance(t, m, Places(x[None], f[None], r[None]), Places(x[None], f[None], r[None]))[:, 0, 0])(Z.X, Z.F, Z.rise)
    cov = jax.vmap(jnp.diag)(prior + own**2) - jnp.einsum("pzk,pzl->zkl", seen, seen)
    return middle, cov, fits


@partial(jax.jit, static_argnames="gust")
def rain_wind(t, sheet, gust, P, votes, X):
    """The rain wind at some places: the middles (place, part) and the covariance of its two parts."""
    _, L, pull = solve(t, sheet, gust, P, votes)
    k = wind_kernel(t, X, P.X)
    C = k[:, :, None] * P.rise  # (place, gauge, part)
    CA = jnp.einsum("zxc,xb->zcxb", C, votes.A[:, 0]).reshape(2 * len(X), -1)
    seen = solve_triangular(L, CA.T, lower=True).reshape(-1, len(X), 2)
    prior = wind_kernel(t, X[:1], X[:1])[0, 0]
    return jnp.einsum("zxc,x->zc", C, pull[:, 0]), prior * jnp.eye(2) - jnp.einsum("pzc,pzd->zcd", seen, seen)


@partial(jax.jit, static_argnames="gust")
def worth_of(t, sheet, gust, P, votes):
    """What the last feature is worth in the location, log μ for each unit: the middle and the spread."""
    _, L, pull = solve(t, sheet, gust, P, votes)
    b = sheet.reach[0, -1] ** 2 * P.F[:, -1]
    seen = solve_triangular(L, jnp.einsum("x,xb->xb", b, votes.A[:, 0]).ravel(), lower=True)
    return b @ pull[:, 0], jnp.sqrt(sheet.reach[0, -1] ** 2 - seen @ seen)


@partial(jax.jit, static_argnames="gust")
def slopes(t, sheet, gust, P, votes):
    """The middles of what all features are worth in the location, the constant first."""
    return sheet.reach[0] ** 2 * (P.F.T @ solve(t, sheet, gust, P, votes)[2][:, 0])


class Fit(NamedTuple):
    """Weighted draws of the dials."""

    t: np.ndarray
    weight: np.ndarray
    evidence: float
    model: Model
    top: np.ndarray  # the dials at the top of the posterior

    def worth(self):
        return 1 / (self.weight**2).sum()

    def even(self, many):
        """`many` draws of the dials that count alike."""
        c = np.cumsum(self.weight)
        return self.t[np.minimum(np.searchsorted(c / c[-1], (np.arange(many) + 0.5) / many), len(c) - 1)]


def each(ask, asked):
    """`ask` for many things, a few at a time, since one of them uses about one core."""
    with ThreadPoolExecutor(FIELDS["cores"]) as pool:
        return list(pool.map(ask, asked))


def settle(m, P, votes, *, seed, many=CONFIG["last"], start=None):
    """The posterior of the dials: climb to its top, see how sharp it is there, and draw from a wide Student t that moves to where the weight is."""
    p = number_of_dials(m)
    ask = lambda t: solve(t, m.sheet, m.gust, P, votes)[0]
    climb = jax.jit(jax.value_and_grad(lambda t: 0.5 * t @ t - ask(t)))
    down = lambda t: tuple(np.asarray(v, float) for v in climb(jnp.asarray(t)))
    first = np.zeros(p) if start is None else np.r_[start, np.zeros(p - len(start))]
    top = minimize(down, first, jac=True, method="L-BFGS-B", options=dict(gtol=CONFIG["flat"], maxiter=CONFIG["climb"])).x
    e = CONFIG["step"]
    sides = each(lambda d: down(top + d)[1], np.concatenate([e * np.eye(p), -e * np.eye(p)]))
    H = (np.stack(sides[:p]) - np.stack(sides[p:])) / (2 * e)
    size, turn = np.linalg.eigh((H + H.T) / 2)
    # never wider than the prior, a standard normal
    m0, C = top, (turn / np.maximum(size, 1.0)) @ turn.T * CONFIG["widen"] ** 2
    rng, nu = np.random.default_rng(seed), FIELDS["tails"]

    def weighed(draws, m0, C):
        z = rng.normal(size=(draws, p)) / np.sqrt(rng.chisquare(nu, (draws, 1)) / nu)
        T = m0 + z @ np.linalg.cholesky(C).T
        log_w = np.array(each(lambda t: float(ask(jnp.asarray(t))), T))
        return T, log_w + norm.logpdf(T).sum(1) - multivariate_t.logpdf(T, m0, C, df=nu)

    good = False
    for i in range(CONFIG["rounds"] + 1):
        ends = good or i == CONFIG["rounds"]
        draws = many if ends else CONFIG["search"]
        T, log_w = weighed(draws, m0, C)
        w = np.exp(log_w - log_w.max())
        if ends:
            break
        # the posterior leans to one side, so each round starts from the draws of the one before
        soft = w / w.sum()
        good = 1 / (soft**2).sum() > CONFIG["good"] * draws
        while 1 / (soft**2).sum() < CONFIG["enough"] * p:
            soft = soft ** FIELDS["soften"]
            soft /= soft.sum()
        m0, C = moments(T, soft)
    # a posterior with two tops needs more draws from the same place
    for _ in range(CONFIG["again"]):
        if 1 / ((w / w.sum()) ** 2).sum() >= CONFIG["least"]:
            break
        T, log_w = (np.concatenate(v) for v in zip((T, log_w), weighed(many, m0, C), strict=True))
        w = np.exp(log_w - log_w.max())
    fit = Fit(T, w / w.sum(), float(np.log(w.mean()) + log_w.max()), m, top)
    if fit.worth() < CONFIG["least"]:
        raise ValueError(f"the draws of the dials are worth only {fit.worth():.0f}")
    return fit


def winds(where):
    """The mean wind of ERA5 on the wettest days of each gauge, m/s: (gauge, part), and the number of days."""
    days = pd.read_csv(HERE / "hillsides/winds.csv").groupby("station_id")[["east", "north"]]
    return days.mean().loc[where.index].to_numpy(), days.size().loc[where.index].to_numpy()


def blown(X, teachers, wind, days):
    """The wind of the wettest days at some places, from the gauges around: a mean with a bell curve as weights."""
    away = np.sqrt(((np.asarray(X)[:, None] - np.asarray(teachers)[None]) ** 2).sum(-1))
    w = np.exp(-0.5 * (away / CONFIG["around"]) ** 2) * days
    return w @ wind / w.sum(1, keepdims=True)


def lift(wind, rise):
    """How fast air that follows the ground is lifted, cm/s: u · ∇h, with u in m/s and ∇h in units of `CONFIG["rise"]` m per km."""
    return (wind * np.asarray(rise)).sum(1) * CONFIG["rise"] / 10


class Network(NamedTuple):
    where: pd.DataFrame
    y: np.ndarray  # (gauge, year), mm
    votes: Votes
    land: np.ndarray  # (gauge, feature), one first
    X: np.ndarray
    rises: np.ndarray  # (width, gauge, 2)


def network():
    """All 706 gauges."""
    (long, _, y), (short, tops) = stations(), gauges()
    where = pd.concat([long, short])
    y = np.concatenate([y, tops])
    land = pd.read_csv(HERE / "data/iberia_land.csv", index_col="station_id").loc[where.index]
    votes = Votes(*(jnp.asarray(v) for v in votes_of(y, seed=CONFIG["seed"])))
    with np.load(HERE / "hillsides/rises.npz") as f:
        rises, widths = f["gauges"].astype(float) / CONFIG["rise"], f["widths"].tolist()
    return Network(where, y, votes, design(features(land, where.altitude), LAND), ball(where.lat, where.lon), rises), widths


def places(X, land, rise, more=None):
    F = land if more is None else np.c_[land, more]
    return Places(jnp.asarray(X), jnp.asarray(F), jnp.asarray(rise))

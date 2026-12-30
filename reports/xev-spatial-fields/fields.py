"""What the pages of chapter 13 share: the numbers of a GEV as fields over a map, learned from many stations.

A place has a few numbers v (location, scale, shape; for a trend also a slope). Number k is

    v_k(s) = centre_k + Σ_f φ_kf(s) β_kf + g_k(s) + e_k(s),

with β_kf ~ N(0, reach_kf²), a Gaussian process g_k ~ GP(0, Matérn-3/2) and a bit e_k ~ N(0, own_k²) that a place shares with nobody. The first φ is one.

Each station's record is boiled down to a Gaussian in v first, its *vote* (`rain.votes_of`, `heat.votes_of`). Then all but the dials (size, length and own of each number) is linear algebra. The dials are weighted draws.
"""

from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import kernellib as kl
import numpy as np
from jax.scipy.linalg import cho_solve, solve_triangular
from jax.scipy.special import ndtr, ndtri
from scipy.stats import multivariate_t, norm

from geobench.tutorials.settings import read_settings


jax.config.update("jax_enable_x64", True)
HERE = Path(__file__).parent
CONFIG = read_settings(__file__)
RADIUS = 6371.0  # km
TINY = 1e-8


def ball(lat, lon):
    """Places as points in space, km: up to 1000 km, the straight line between two of them is within 0.1 % of the way along the ground."""
    a, b = np.radians(np.asarray(lat, float)), np.radians(np.asarray(lon, float))
    return RADIUS * np.stack(
        [np.cos(a) * np.cos(b), np.cos(a) * np.sin(b), np.sin(a)], -1
    )


class Votes(NamedTuple):
    """What each record says about the numbers of its station: log p(y | v) ≈ −½ vᵀWv + hᵀv, with W = A Aᵀ."""

    A: np.ndarray  # (station, number, number)
    h: np.ndarray  # (station, number)

    def without(self, some):
        """The same votes, but those of `some` stations say nothing."""
        keep = ~np.asarray(some)
        return Votes(self.A * keep[:, None, None], self.h * keep[:, None])


def vote(mean, cov, precision, pull):
    """The votes behind posteriors with these means and covariances: the prior N(precision⁻¹ pull, precision⁻¹) taken out again."""
    Q = np.linalg.inv(cov)
    size, turn = np.linalg.eigh(Q - precision)
    # a short record can say less than nothing about a number after rounding
    size = np.maximum(size, CONFIG["least_vote"])
    h = np.einsum("jkl,jl->jk", Q, mean) - pull
    return Votes(turn * np.sqrt(size)[:, None], h)


def said(votes):
    """The middle and the spread of the votes, on their own."""
    W = np.einsum("jab,jcb->jac", votes.A, votes.A)
    cov = np.linalg.inv(W)
    return np.einsum("jab,jb->ja", cov, votes.h), np.sqrt(
        np.einsum("jaa->ja", cov)
    )


class Sheet(NamedTuple):
    """What the fields may look like, before any record: one entry for each number."""

    centre: jax.Array  # (number,)
    reach: jax.Array  # (number, feature): spread of the coefficients, 0 where a number doesn't use a feature
    field: jax.Array  # (number,): 1 if the number has a Gaussian process
    alone: jax.Array  # (number,): 1 if each place has its own bit on top
    size: jax.Array  # (number,): of the half-normal priors
    own: jax.Array  # (number,)
    length: jax.Array  # (number, 2): the logarithm of the lengthscale in km, middle and spread


def sheet(kind, field, reach=None, alone=None):
    """The priors of `kind` in the settings, with a Gaussian process on the numbers of `field`. `reach` are the features' spreads after the constant."""
    c = CONFIG["kinds"][kind]
    q = len(c["centre"])
    first = np.array(c["reach"], float)[:, None]
    reach = first if reach is None else np.concatenate([first, np.array(reach)], 1)
    size = np.array(c["size"], float)
    return Sheet(
        jnp.asarray(c["centre"], float),
        jnp.asarray(reach, float),
        jnp.asarray(field, float),
        jnp.asarray(field if alone is None else alone, float),
        jnp.asarray(size),
        jnp.asarray(size * CONFIG["own"]),
        jnp.asarray([CONFIG["length"]] * q, float),
    )


def matern(size, length, X, Z):
    return kl.Matern(nu=1.5, lengthscale=length, variance=size**2)(X, Z)


def half(u, size):
    """A half-normal number of this size, from a standard normal one."""
    return size * ndtri(0.5 + 0.5 * ndtr(u))


def dials(t, sheet):
    """Size, length and own of each number. They come from standard normal numbers t (dial,), so that the prior is a round cloud, and the posterior nearly one."""
    a, b, c = t.reshape(3, -1)
    mid, wide = sheet.length.T
    size = half(a, sheet.size) * jnp.sqrt(sheet.field)
    return size, jnp.exp(mid + wide * b), half(c, sheet.own) * jnp.sqrt(sheet.alone)


def between(sheet, size, length, X, Z, F, G):
    """The covariance of the numbers at X with those at Z, without the own bits: (number, x, z)."""
    smooth = jax.vmap(lambda s, r: matern(s, r, X, Z))(size, length)
    return smooth + jnp.einsum("xf,kf,zf->kxz", F, sheet.reach**2, G)


def solve(t, sheet, X, F, votes):
    """How well the dials explain the votes, and what a prediction needs: the root L of B = I + Aᵀ K A, and the weights Aᵀ-side."""
    n, q = votes.h.shape
    size, length, own = dials(t, sheet)
    K = between(sheet, size, length, X, X, F, F)
    K = K + (own**2 + TINY)[:, None, None] * jnp.eye(n)
    A = votes.A
    B = jnp.einsum("iab,aij,jac->ibjc", A, K, A).reshape(n * q, n * q)
    L = jnp.linalg.cholesky(B + jnp.eye(n * q))
    h = votes.h - jnp.einsum("iab,icb,c->ia", A, A, sheet.centre)
    Kh = jnp.einsum("aij,ja->ia", K, h)
    u = solve_triangular(L, jnp.einsum("iab,ia->ib", A, Kh).ravel(), lower=True)
    fits = 0.5 * (h * Kh).sum() - 0.5 * u @ u - jnp.log(jnp.diag(L)).sum()
    return fits, L


@jax.jit
def some_heights(T, sheet, X, F, votes):
    return jax.lax.map(lambda t: solve(t, sheet, X, F, votes)[0], T)


def heights(T, sheet, X, F, votes):
    """How well many dials explain the votes, in nats. In blocks of one size, so that it is compiled once."""
    step = CONFIG["block"]
    if len(T) % step:
        raise ValueError(f"{len(T)} dials do not fill blocks of {step}")
    parts = np.asarray(T).reshape(-1, step, T.shape[1])
    ask = lambda q: np.asarray(some_heights(q, sheet, X, F, votes))
    first = ask(parts[0])  # compiled once, before the others start
    with ThreadPoolExecutor(CONFIG["cores"]) as pool:
        return np.concatenate([first, *pool.map(ask, parts[1:])])


class Learned(NamedTuple):
    """Weighted draws of the dials, and what they were learned from."""

    t: np.ndarray  # (draw, 3 · number): standard normal before the votes, see `dials`
    weight: np.ndarray  # (draw,)
    evidence: float  # log p(votes), up to a constant that all models of the same votes share
    sheet: Sheet
    X: jax.Array
    F: jax.Array
    votes: Votes

    def worth(self):
        return 1 / (self.weight**2).sum()

    def told(self):
        """Size, length and own of each number: the median and the ends of 90 %."""
        each = jax.vmap(lambda t: jnp.stack(dials(t, self.sheet)))(jnp.asarray(self.t))
        order = np.argsort(np.asarray(each), 0)
        values = np.take_along_axis(np.asarray(each), order, 0)
        c = np.cumsum(self.weight[order], 0)
        at = [np.argmax(c >= share, 0) for share in CONFIG["ends"]]
        out = np.stack([np.take_along_axis(values, a[None], 0)[0] for a in at], -1)
        return dict(zip(("size", "length", "own"), out.tolist(), strict=True))


def constant(n):
    return np.ones((n, 1))


def moments(T, weight):
    """The middle and the covariance of weighted draws, a little wider."""
    p = T.shape[1]
    C = np.cov(T.T, aweights=weight).reshape(p, p)
    return weight @ T, CONFIG["widen"] * C + 1e-4 * np.eye(p)


def learn(votes, X, sheet, F=None, *, seed, last=CONFIG["last"], ask=heights):
    """The posterior of the dials by importance sampling: rounds of a wide Student t that moves to where the weight is. `ask` says how well dials explain the votes."""
    F = jnp.asarray(constant(len(X)) if F is None else F)
    X, q = jnp.asarray(X), votes.h.shape[1]
    votes = Votes(*(jnp.asarray(v) for v in votes))
    used = np.concatenate([sheet.field, sheet.field, sheet.alone]) > 0
    first = np.zeros(3 * q)
    if not used.any():
        fits, _ = solve(jnp.asarray(first), sheet, X, F, votes)
        return Learned(first[None], np.ones(1), float(fits), sheet, X, F, votes)

    rng, nu, p = np.random.default_rng(seed), CONFIG["tails"], int(used.sum())
    m, C = np.zeros(p), np.eye(p)
    good = False
    for i in range(CONFIG["rounds"] + 1):
        ends = good or i == CONFIG["rounds"]
        many = last if ends else CONFIG["search"]
        L = np.linalg.cholesky(C)
        z = rng.normal(size=(many, p)) / np.sqrt(rng.chisquare(nu, (many, 1)) / nu)
        T = np.tile(first, (many, 1))
        T[:, used] = m + z @ L.T
        # the evidence of the votes, times the prior, over the density of the proposals
        log_w = ask(T, sheet, X, F, votes)
        log_w = log_w + norm.logpdf(T[:, used]).sum(1)
        log_w = log_w - multivariate_t.logpdf(T[:, used], m, C, df=nu)
        log_w = np.where(np.isfinite(log_w), log_w, -np.inf)
        top = log_w.max()
        w = np.exp(log_w - top)
        evidence = float(np.log(w.mean()) + top)
        w /= w.sum()
        if ends:
            break
        # flatten the weights while too few draws carry them
        soft = w
        while 1 / (soft**2).sum() < min(CONFIG["enough"] * p, many / 4):
            soft = soft**CONFIG["soften"]
            soft /= soft.sum()
        good = 1 / (w**2).sum() > CONFIG["good"] * many
        m, C = moments(T[:, used], soft)
    return Learned(T, w, evidence, sheet, X, F, votes)


def again(fit, votes, many=CONFIG["again"], *, seed):
    """The posterior of the dials for nearly the same votes, for example without some stations: draws of `fit`, weighted by how much better or worse they explain the new votes."""
    c = np.cumsum(fit.weight)
    points = (np.arange(many) + np.random.default_rng(seed).random()) / many
    T = fit.t[np.minimum(np.searchsorted(c / c[-1], points), len(c) - 1)]
    votes = Votes(*(jnp.asarray(v) for v in votes))
    ask = lambda v: heights(T, fit.sheet, fit.X, fit.F, v)
    log_w = ask(votes) - ask(fit.votes)
    w = np.exp(log_w - log_w.max())
    return fit._replace(t=T, weight=w / w.sum(), evidence=np.nan, votes=votes)


@partial(jax.jit, static_argnames=("own", "field", "each"))
def group(asked, sheet, X, F, votes, Z, G, own, field, each):
    """`each` draws of the numbers at new places for one draw of the dials: a draw from the prior at the stations and the places, moved by what the votes say about it (Matheron's rule)."""
    t, key = asked
    (n, q), m, s, A = votes.h.shape, len(G), sheet, votes.A
    size, length, alone = dials(t, s)
    _, L = solve(t, s, X, F, votes)
    a, b, c, d, e = jax.random.split(key, 5)
    beta = jax.random.normal(a, (each, q, F.shape[1])) * s.reach
    every = jnp.concatenate([X, Z]) if field else X
    K = jax.vmap(lambda u, r: matern(u, r, every, every))(size, length)
    tiny = (CONFIG["jitter"] * size**2 + TINY)[:, None, None] * jnp.eye(len(every))
    root = jnp.linalg.cholesky(K + tiny)
    g = jax.random.normal(b, (each, len(every), q))
    g = jnp.einsum("knm,rmk->rnk", root, g)
    cross = jnp.einsum("xf,kf,zf->kxz", G, s.reach**2, F)
    at_Z = s.centre + jnp.einsum("nf,rkf->rnk", G, beta)
    if field:
        cross = between(s, size, length, Z, X, G, F)
        at_Z = at_Z + g[:, n:]
    at_X = s.centre + jnp.einsum("nf,rkf->rnk", F, beta) + g[:, :n]
    at_X = at_X + alone * jax.random.normal(c, (each, n, q))
    # A⁻¹ h, with A = U √E: the votes in units of their own noise, and nothing for a station without a vote
    strength = jnp.maximum(jnp.square(A).sum(1), TINY)
    z = jnp.einsum("iab,ia->ib", A, votes.h) / strength
    off = z - jnp.einsum("iab,ria->rib", A, at_X) - jax.random.normal(d, (each, n, q))
    w = cho_solve((L, True), off.reshape(each, -1).T).T.reshape(each, n, q)
    moved = at_Z + jnp.einsum("kzx,xka,rxa->rzk", cross, A, w)
    return moved + alone * jax.random.normal(e, moved.shape) if own else moved


def draw(fit, Z=None, G=None, own=True, field=True, many=CONFIG["draws"], *, seed):
    """Draws of the numbers at new places, all places together: (draw, place, number).

    `Z` are points of `ball`, `G` their features. `own=False` leaves out the bit that only a place has, and `field=False` the Gaussian process, so that the features are left.
    """
    G = jnp.asarray(constant(len(Z)) if G is None else G)
    Z = jnp.zeros((0, 3)) if Z is None else jnp.asarray(Z)
    each = CONFIG["each"]
    groups = -(-many // each)
    # evenly spaced points in the sum of the weights: each dial as often as it should be
    c = np.cumsum(fit.weight)
    points = (np.arange(groups) + np.random.default_rng(seed).random()) / groups
    T = jnp.asarray(fit.t[np.minimum(np.searchsorted(c / c[-1], points), len(c) - 1)])
    keys = jax.random.split(jax.random.PRNGKey(seed), groups)
    votes = Votes(*(jnp.asarray(v) for v in fit.votes))
    ask = lambda q: group(q, fit.sheet, fit.X, fit.F, votes, Z, G, own, field, each)
    # one after the other: each one uses all cores, and two at once can wait for each other
    return np.concatenate([np.asarray(ask(q)) for q in zip(T, keys, strict=True)])[:many]

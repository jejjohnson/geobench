"""The bottles, the prior, the readings with their likelihoods, and the posterior for all of them.

`f` is always the logarithm of the number of cells per litre, except for the two likelihoods that can't know it
(`seen` and `softmax`), whose `f` has no unit. Every likelihood of one `f` is a function `log p(y | f, extra)`.
"""

from functools import partial
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import scipy.optimize as so
from jax.scipy.linalg import cho_solve, solve_triangular
from jax.scipy.special import gammaln, log_ndtr, ndtr

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


jax.config.update("jax_enable_x64", True)

HERE = Path(__file__).parent
SEED = CONFIG["seed"]
LITRES = CONFIG["litres"]  # what the laboratory puts under the microscope
LIMIT = np.log(1 / LITRES)  # one cell in 3 mL
BOUNDS = np.log(
    [1 / LITRES, 1e4, 1e5, 1e6]
)  # between the five categories of the archive
FISH = np.log(CONFIG["fish"])  # cells per litre from which fish probably die
TURN = np.radians(
    CONFIG["turn"]
)  # the coast runs from the south-east to the north-west
DEGREE = 111.2  # km
# On the diagonal of the prior. It must not grow with the size of the field: Poisson then takes a huge size, to get the
# scatter between bottles that it lacks, and Laplace is no longer accurate.
JITTER = CONFIG["jitter"]


class Bottles(NamedTuple):
    where: (
        np.ndarray
    )  # (N, 3): km along the coast, km away from it (to the east), day of August
    count: np.ndarray  # (N,), cells in 3 mL
    litre: np.ndarray  # (N,), cells per litre
    kind: np.ndarray  # (N,), the category, 0 to 4
    salinity: np.ndarray  # (N,), NaN where nobody measured it


def flat(lat, lon):
    """Degrees to km along the coast and away from it, around 27° N, 82.5° W."""
    east, north = (
        (np.asarray(lon) + 82.5) * DEGREE * np.cos(np.radians(27.0)),
        (np.asarray(lat) - 27.0) * DEGREE,
    )
    return np.stack(
        [
            north * np.cos(TURN) - east * np.sin(TURN),
            east * np.cos(TURN) + north * np.sin(TURN),
        ],
        -1,
    )


def read():
    with np.load(HERE / "data/bottles.npz") as file:
        lat, lon, day, litre, salinity = (
            file[name] for name in ("lat", "lon", "day", "cells", "salinity")
        )
    # one bottle with 22 cells per litre is at least one cell
    count = np.maximum(np.round(litre * LITRES), litre > 0)
    kind = np.where(
        litre > 0, 1 + np.searchsorted([1e4, 1e5, 1e6], litre, side="right"), 0
    )
    return Bottles(
        np.column_stack([flat(lat, lon), day]),
        count.astype(float),
        litre,
        kind,
        salinity,
    )


# ---- the prior: a constant and a Matérn-3/2 with three reaches. p = (mean, log size, log reaches (3), extra)
def kernel(p, a, b):
    a, b = a / jnp.exp(p[2:5]), b / jnp.exp(p[2:5])
    r = jnp.sqrt(
        3
        * jnp.maximum((a**2).sum(1)[:, None] + (b**2).sum(1)[None] - 2 * a @ b.T, 1e-14)
    )
    return jnp.exp(2 * p[1]) * (1 + r) * jnp.exp(-r)


def prior(p, x):
    return kernel(p, x, x) + JITTER * jnp.eye(len(x))


# ---- the likelihoods, one reading at a time: log p(y | f, extra)
def poisson(y, f, extra):
    rate = f + jnp.log(LITRES)
    return y * rate - jnp.exp(rate) - gammaln(y + 1)


def negbin(y, f, extra):
    """Poisson, with a rate that differs from bottle to bottle: variance μ + μ²/α."""
    alpha, rate = jnp.exp(extra), f + jnp.log(LITRES)
    both = jnp.logaddexp(extra, rate)
    return (
        gammaln(y + alpha)
        - gammaln(alpha)
        - gammaln(y + 1)
        + alpha * (extra - both)
        + y * (rate - both)
    )


def seen(y, f, extra):
    return y * f - jnp.logaddexp(0.0, f)


def censored(y, f, extra):
    """y = log cells per litre, and −∞ (here: anything below the limit) if no cell was seen."""
    sigma = jnp.exp(extra)
    below = y < LIMIT - 1e-3
    known = (
        -0.5 * ((jnp.where(below, f, y) - f) / sigma) ** 2
        - extra
        - 0.5 * jnp.log(2 * jnp.pi)
    )
    return jnp.where(below, log_ndtr((LIMIT - f) / sigma), known)


def gaussian(y, f, extra):
    return -0.5 * ((y - f) / jnp.exp(extra)) ** 2 - extra - 0.5 * jnp.log(2 * jnp.pi)


def ordered(y, f, extra):
    """y = the category: f plus an error lies between two known bounds."""
    k, edges = (
        y.astype(int),
        jnp.concatenate([jnp.array([-1e9]), BOUNDS, jnp.array([1e9])]),
    )
    low, high = (edges[k] - f) / jnp.exp(extra), (edges[k + 1] - f) / jnp.exp(extra)
    # Φ(b) − Φ(a) from the side where both are small
    a, b = jnp.where(low > 0, -high, low), jnp.where(low > 0, -low, high)
    top, bottom = log_ndtr(b), log_ndtr(a)
    return top + jnp.log(-jnp.expm1(jnp.minimum(bottom - top, -1e-12)))


def student(y, f, extra, nu=4.0):
    z = (y - f) / jnp.exp(extra)
    return (
        gammaln((nu + 1) / 2)
        - gammaln(nu / 2)
        - 0.5 * jnp.log(nu * jnp.pi)
        - extra
        - (nu + 1) / 2 * jnp.log1p(z**2 / nu)
    )


LIKELIHOODS = dict(
    poisson=poisson,
    negbin=negbin,
    seen=seen,
    fish=seen,
    censored=censored,
    plus_one=gaussian,
    ordered=ordered,
)
START = np.array(
    [v if i in (0, 5) else np.log(v) for i, v in enumerate(CONFIG["start"])]
)
GUESS = {name: START.copy() for name in LIKELIHOODS}
GUESS["negbin"][5] = np.log(CONFIG["start_negbin"])
GUESS["seen"][0] = GUESS["fish"][0] = 0.0
FIXED = CONFIG["fixed"]  # settings that the likelihood doesn't have


def as_read(name, b):
    """What the likelihood `name` gets to see of the bottles."""
    if name in ("poisson", "negbin"):
        return b.count
    if name == "seen":
        return (b.count > 0).astype(float)
    if name == "fish":
        return (b.litre >= 1e5).astype(float)
    if name == "censored":
        return np.log(np.where(b.litre > 0, np.maximum(b.litre, 1 / LITRES), 1.0))
    if name == "plus_one":
        return np.log(b.litre + 1.0)
    return b.kind.astype(float)


# ---- Laplace: the mode by Newton with a line search, its sites and its evidence
def slopes(log_p, y, f, extra):
    g = jax.grad(log_p, argnums=1)
    h = jax.grad(lambda a, b, c: g(a, b, c), argnums=1)
    return jax.vmap(g, (0, 0, None))(y, f, extra), jnp.maximum(
        -jax.vmap(h, (0, 0, None))(y, f, extra), 1e-8
    )


def newton(log_p, K, mean, y, f, extra):
    """One full Newton step from `f`: the weights a with f = mean + K a, and the factor of B = I + W½ K W½."""
    g, w = slopes(log_p, y, f, extra)
    s = jnp.sqrt(w)
    root = jnp.linalg.cholesky(jnp.eye(len(y)) + s[:, None] * K * s)
    b = w * (f - mean) + g
    return b - s * cho_solve((root, True), s * (K @ b)), root, s


def top(log_p, K, mean, y, extra):
    """The mode of p(f | y) and the number of Newton steps. Each step takes the best of 14 lengths."""
    steps = 0.5 ** jnp.arange(14)
    height = lambda a, f: (
        jax.vmap(log_p, (0, 0, None))(y, f, extra).sum() - 0.5 * a @ (f - mean)
    )

    def go(state):
        a, f, now, _, k = state
        d = newton(log_p, K, mean, y, f, extra)[0] - a
        Kd = K @ d
        tried = jax.vmap(lambda s: height(a + s * d, f + s * Kd))(steps)
        best = jnp.nanargmax(jnp.where(jnp.isfinite(tried), tried, -jnp.inf))
        return (
            a + steps[best] * d,
            f + steps[best] * Kd,
            tried[best],
            tried[best] - now,
            k + 1,
        )

    a, f = jnp.zeros(len(y)), mean * jnp.ones(len(y))
    a, f, *_, k = jax.lax.while_loop(
        lambda s: (s[3] > 1e-9) & (s[4] < 200), go, (a, f, height(a, f), jnp.inf, 0)
    )
    return f, k


def score(log_p, K, mean, y, f, extra):
    """Laplace's log p(y) at the mode `f`. The last Newton step carries the gradient of the mode in the settings."""
    a, _, _ = newton(log_p, K, mean, y, jax.lax.stop_gradient(f), extra)
    f = mean + K @ a
    _, w = slopes(log_p, y, f, extra)
    s = jnp.sqrt(w)
    root = jnp.linalg.cholesky(jnp.eye(len(y)) + s[:, None] * K * s)
    return (
        jax.vmap(log_p, (0, 0, None))(y, f, extra).sum()
        - 0.5 * a @ (f - mean)
        - jnp.log(jnp.diag(root)).sum()
    )


def elsewhere(log_p, K, mean, y, f, extra, cross, mean_new=None):
    """Mean of `f` at new places, and what the readings take off the prior covariance there, as a factor."""
    _, root, s = newton(log_p, K, mean, y, f, extra)
    g, _ = slopes(log_p, y, f, extra)
    return (mean if mean_new is None else mean_new) + cross.T @ g, solve_triangular(
        root, s[:, None] * cross, lower=True
    )


mode = jax.jit(
    lambda log_p, p, x, y: top(log_p, prior(p, x), p[0], y, p[5]), static_argnums=0
)
evidence = jax.jit(
    lambda log_p, p, x, y, f: score(log_p, prior(p, x), p[0], y, f, p[5]),
    static_argnums=0,
)
grad_evidence = jax.jit(jax.value_and_grad(evidence, argnums=1), static_argnums=0)


@partial(jax.jit, static_argnums=0)
def predict(log_p, p, x, y, f, new):
    """Mean and variance of `f` at new places."""
    mean, t = elsewhere(log_p, prior(p, x), p[0], y, f, p[5], kernel(p, x, new))
    return mean, jnp.exp(2 * p[1]) - (t**2).sum(0)


def climb(name, x, y, start=None, steps=60):
    """The settings with the highest evidence, that evidence, and the mode."""
    log_p, start = (
        LIKELIHOODS[name],
        np.asarray(GUESS[name] if start is None else start, float),
    )
    x, y, hold = jnp.asarray(x), jnp.asarray(y), list(FIXED.get(name, ()))

    def down(p):
        f, _ = mode(log_p, jnp.asarray(p), x, y)
        value, slope = grad_evidence(log_p, jnp.asarray(p), x, y, f)
        value, slope = float(value), np.array(slope)
        slope[hold] = 0.0
        return (
            (-value, -slope)
            if np.isfinite(value) and np.isfinite(slope).all()
            else (1e8, 0 * slope)
        )

    # so that the first step of the search changes no setting by more than a factor of 1.6
    unit = 0.5 / np.abs(down(start)[1]).max()
    box = [(-30, 60), (-3, 6), (0.0, 7.0), (0.0, 7.0), (-1.0, 6.0), (-5, 5)]
    best = so.minimize(
        lambda p: [unit * v for v in down(p)],
        start,
        jac=True,
        method="L-BFGS-B",
        bounds=box,
        options=dict(maxiter=steps, ftol=1e-10),
    )
    f, _ = mode(log_p, jnp.asarray(best.x), x, y)
    return best.x, -float(best.fun) / unit, f


# ---- from f to an answer in the unit of the reading
NODES, WEIGHTS = np.polynomial.hermite_e.hermegauss(40)
WEIGHTS = WEIGHTS / WEIGHTS.sum()


def negbin_below(cells, f, alpha):
    """P(count ≤ cells) for a rate 0.003 exp(f)."""
    from scipy.stats import nbinom

    return nbinom.cdf(cells, alpha, alpha / (alpha + LITRES * np.exp(f)))


def answers(name, p, mean, var):
    """(M, 5): the chance of each category for a new bottle, for a likelihood that knows the unit."""
    from scipy.stats import norm, poisson as pois

    f = (
        np.asarray(mean)[:, None]
        + np.sqrt(np.maximum(np.asarray(var), 0))[:, None] * NODES
    )
    # no cell, and fewer than 10,000, 100,000 and a million cells per litre
    most = np.array([0.0, 29.0, 299.0, 2999.0])
    if name == "negbin":
        below = np.stack([negbin_below(c, f, np.exp(p[5])) for c in most], -1)
    elif name == "poisson":
        below = np.stack([pois.cdf(c, LITRES * np.exp(f)) for c in most], -1)
    elif name in ("censored", "ordered", "plus_one"):
        below = np.stack([norm.cdf((edge - f) / np.exp(p[5])) for edge in BOUNDS], -1)
    else:
        raise ValueError(name)
    cdf = np.concatenate(
        [
            np.zeros((len(f), 1)),
            (below * WEIGHTS[:, None]).sum(1),
            np.ones((len(f), 1)),
        ],
        1,
    )
    return np.maximum(np.diff(cdf, axis=1), 0)


def chance(mean, var):
    """P(yes) for the logit link, averaged over f."""
    f = (
        np.asarray(mean)[:, None]
        + np.sqrt(np.maximum(np.asarray(var), 0))[:, None] * NODES
    )
    return (WEIGHTS / (1 + np.exp(-f))).sum(1)


def named(p):
    return dict(
        zip(
            ("mean", "size", "along", "away", "days", "extra"),
            [round(float(p[0]), 3), *np.exp(np.asarray(p)[1:6]).round(4).tolist()],
            strict=True,
        )
    )

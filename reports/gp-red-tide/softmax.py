"""Five functions instead of one: the softmax likelihood over the categories, by Laplace.

The five functions share the settings of the prior, plus a constant each. The algebra is Algorithms 3.3 and 3.4 of
Rasmussen and Williams (2006): five N × N factors and one more, instead of one of 5 N × 5 N.
"""

import jax
import jax.numpy as jnp
import numpy as np
import scipy.optimize as so
from jax.scipy.linalg import cho_solve, solve_triangular
from model import SEED, START, kernel, prior

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


KINDS = CONFIG["kinds"]
LEVEL = CONFIG["level"]  # variance of the constant of each function
STEPS = 0.5 ** jnp.arange(10)


def covariance(p, x):
    return prior(p, x) + LEVEL


def step(K, onehot, f):
    """One Newton step from f, (N, C): the weights a with f = K a, the factors of the C small systems and of their sum."""
    share = jax.nn.softmax(f, 1)
    n = len(f)

    def one(d):
        s = jnp.sqrt(d)
        root = jnp.linalg.cholesky(jnp.eye(n) + s[:, None] * K * s)
        half = solve_triangular(root, jnp.diag(s), lower=True)
        return half.T @ half, jnp.log(jnp.diag(root)).sum()

    E, logs = jax.vmap(one, 1)(share)
    whole = jnp.linalg.cholesky(E.sum(0) + 1e-10 * jnp.eye(n))
    # W f = D f − Π Πᵀ f
    b = share * f - share * (share * f).sum(1, keepdims=True) + onehot - share
    c = jnp.einsum("cnm,mc->nc", E, K @ b)
    a = b - c + jnp.einsum("cnm,m->nc", E, cho_solve((whole, True), c.sum(1)))
    return a, E, whole, logs.sum()


def height(onehot, a, f):
    return (onehot * jax.nn.log_softmax(f, 1)).sum() - 0.5 * (a * f).sum()


@jax.jit
def mode(p, x, onehot):
    K = covariance(p, x)

    def go(state):
        a, f, now, _, k = state
        d = step(K, onehot, f)[0] - a
        Kd = K @ d
        tried = jax.vmap(lambda s: height(onehot, a + s * d, f + s * Kd))(STEPS)
        best = jnp.argmax(tried)
        return (
            a + STEPS[best] * d,
            f + STEPS[best] * Kd,
            tried[best],
            tried[best] - now,
            k + 1,
        )

    a = f = jnp.zeros_like(onehot)
    return jax.lax.while_loop(
        lambda s: (s[3] > 1e-8) & (s[4] < 60),
        go,
        (a, f, height(onehot, a, f), jnp.inf, 0),
    )[1]


@jax.jit
@jax.value_and_grad
def evidence(p, x, onehot, f):
    K = covariance(p, x)
    a, *_ = step(K, onehot, jax.lax.stop_gradient(f))
    f = K @ a
    _, _, whole, logs = step(K, onehot, f)
    return height(onehot, a, f) - logs - jnp.log(jnp.diag(whole)).sum()


@jax.jit
def predict(p, x, onehot, f, new):
    """Mean (M, C) and covariance (M, C, C) of the five functions at new places."""
    K, cross = covariance(p, x), kernel(p, x, new) + LEVEL
    _, E, whole, _ = step(K, onehot, f)
    mean = cross.T @ (onehot - jax.nn.softmax(f, 1))
    b = jnp.einsum("cnm,mk->cnk", E, cross)
    c = jax.vmap(lambda v: solve_triangular(whole, v, lower=True))(b)
    cov = jnp.einsum("cnk,dnk->kcd", c, c)
    own = jnp.exp(2 * p[1]) + LEVEL - jnp.einsum("nk,cnk->kc", cross, b)
    return mean, cov + jax.vmap(jnp.diag)(own)


def climb(x, kind, start=None, steps=30):
    onehot, x = jax.nn.one_hot(kind.astype(int), KINDS, dtype=float), jnp.asarray(x)

    def down(q):
        p = jnp.concatenate([jnp.zeros(1), jnp.asarray(q), jnp.zeros(1)])
        value, slope = evidence(p, x, onehot, mode(p, x, onehot))
        return -float(value), -np.asarray(slope)[1:5]

    start = np.r_[np.log(2.0), START[2:5]] if start is None else np.asarray(start)
    unit = 0.5 / np.abs(down(start)[1]).max()
    best = so.minimize(
        lambda q: [unit * v for v in down(q)],
        start,
        jac=True,
        method="L-BFGS-B",
        bounds=[(-3, 4), (0, 7), (0, 7), (-1, 6)],
        options=dict(maxiter=steps),
    )
    p = np.r_[0.0, best.x, 0.0]
    return p, -float(best.fun) / unit, mode(jnp.asarray(p), x, onehot), onehot


def answers(mean, cov, draws=4000):
    """(M, C): the chance of each category, averaged over draws of the five functions."""
    e = np.random.default_rng(SEED).normal(size=(draws, KINDS))
    root = np.linalg.cholesky(np.asarray(cov) + 1e-9 * np.eye(KINDS))
    f = np.asarray(mean)[:, None] + np.einsum("mcd,sd->msc", root, e)
    f -= f.max(2, keepdims=True)
    share = np.exp(f)
    return (share / share.sum(2, keepdims=True)).mean(1)

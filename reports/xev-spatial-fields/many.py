"""Fields for many stations, for tutorial 13.6: the model of `fields.py`, with each Gaussian process made of a few shapes. Either random waves (random Fourier features) or bumps round a few chosen places (inducing points, FITC)."""

from dataclasses import replace
from functools import partial

import jax
import jax.numpy as jnp
import kernellib as kl
import numpy as np
from fields import CONFIG as FIELDS, TINY, dials
from jax.scipy.linalg import cho_solve, solve_triangular


KERNEL = kl.Matern(nu=1.5)


def waves(many, X, seed):
    """`many` shapes, half cosines and half sines, whose products are nearly the kernel."""
    return kl.RandomFourierFeatures(many // 2, jax.random.key(seed)).fit(KERNEL, X)


def bumps(many, X, seed):
    """`many` of the places X, each as far as it can be from the ones before."""
    X = np.asarray(X)
    chosen = [int(np.random.default_rng(seed).integers(len(X)))]
    away = ((X - X[chosen[0]]) ** 2).sum(1)
    for _ in range(many - 1):
        chosen.append(int(away.argmax()))
        away = np.minimum(away, ((X - X[chosen[-1]]) ** 2).sum(1))
    return kl.NystromFeatures.from_landmarks(KERNEL, jnp.asarray(X[chosen]), jitter=FIELDS["jitter"])


def shapes(basis, size, length, X):
    """The shapes of a field with this size and lengthscale, at X: (place, shape)."""
    return replace(basis, kernel=kl.Matern(nu=1.5, lengthscale=length, variance=size**2)).features(X)


def table(t, sheet, basis, X, F):
    """All shapes of all numbers at X, the features first: (place, number, shape); and the variance of each place on top, own bit and what the shapes miss: (place, number)."""
    size, length, own = dials(t, sheet)
    q = len(size)
    each = jnp.stack([shapes(basis, size[k], length[k], X) for k in range(q)], 1)
    blocks = jnp.concatenate([F[:, None] * sheet.reach, each], 2)
    missed = jnp.maximum(size**2 - (each**2).sum(2), 0.0) if isinstance(basis, kl.NystromFeatures) else jnp.zeros((len(X), q))
    # one block of shapes for each number, zero elsewhere
    H = blocks[:, :, None] * jnp.eye(q)[None, :, :, None]
    return H.reshape(len(X), q, -1), own**2 + TINY + missed, own


@jax.jit
def solve(t, sheet, basis, X, F, votes):
    """How well the dials explain the votes, in nats, and the posterior of the coefficients: root of the precision, and middle. The same numbers as `fields.solve` if the shapes give the kernel."""
    H, extra, _ = table(t, sheet, basis, X, F)
    W = jnp.einsum("jab,jcb->jac", votes.A, votes.A)
    h = votes.h - jnp.einsum("jac,c->ja", W, sheet.centre)
    q = h.shape[1]
    # each place's extra bit is integrated out, place by place
    wide = jnp.eye(q) + W * extra[:, None]
    S = jnp.linalg.solve(wide, W)
    g = jnp.linalg.solve(wide, h[..., None])[..., 0]
    fits = -0.5 * jnp.linalg.slogdet(wide)[1].sum() + 0.5 * (h * extra * g).sum()
    P = jnp.einsum("jap,jab,jbr->pr", H, S, H) + jnp.eye(H.shape[2])
    b = jnp.einsum("jap,ja->p", H, g)
    L = jnp.linalg.cholesky(P)
    w = cho_solve((L, True), b)
    return fits + 0.5 * b @ w - jnp.log(jnp.diag(L)).sum(), L, w


@jax.jit
def tell(t, sheet, basis, X, F, votes, Z, G):
    """Middle and spread of the smooth part of each number at Z: (place, number)."""
    _, L, w = solve(t, sheet, basis, X, F, votes)
    H, extra, own = table(t, sheet, basis, Z, G)
    half = solve_triangular(L, H.reshape(-1, H.shape[2]).T, lower=True)
    var = (half**2).sum(0).reshape(H.shape[:2]) + extra - own**2
    return sheet.centre + H @ w, jnp.sqrt(var)


@partial(jax.jit, static_argnames="each")
def together(t, sheet, basis, X, F, votes, Z, G, key, each):
    """`each` draws of the numbers at Z, with the bits of the place itself: (draw, place, number). The numbers of a place hang together, since a vote ties them; places are drawn one by one."""
    _, L, w = solve(t, sheet, basis, X, F, votes)
    H, extra, _ = table(t, sheet, basis, Z, G)
    half = solve_triangular(L, H.reshape(-1, H.shape[2]).T, lower=True).reshape(-1, *H.shape[:2])
    cov = jnp.einsum("pjk,pjl->jkl", half, half) + extra[:, None] * jnp.eye(H.shape[1])
    z = jax.random.normal(key, (each, *H.shape[:2]))
    return sheet.centre + H @ w + jnp.einsum("jkl,rjl->rjk", jnp.linalg.cholesky(cov), z)


def thin_heights(basis):
    """What `fields.learn` asks for, with the shapes of `basis` in place of the kernel."""

    @jax.jit
    def many(T, sheet, X, F, votes):
        return jax.lax.map(lambda t: solve(t, sheet, basis, X, F, votes)[0], T)

    return lambda T, *rest: np.asarray(many(jnp.asarray(T), *rest))

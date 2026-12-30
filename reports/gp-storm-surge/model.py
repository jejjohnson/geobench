"""GPs that share something, for the highest level at the points of the coast as a function of the storm.

Everything here is a sum of `mixing matrix ⊗ kernel of the storms`, for storms scaled to the unit box:
- `alone`: every point has a GP of its own; they share the settings;
- `two`: the coarse and the fine simulator at one point, fine = ratio · coarse + rest, with a GP for coarse and for rest;
- `latents`: the points are sums of a few functions (orthogonal mixing), which are fitted one by one.
Settings are the most likely ones under wide priors.
"""

import gaussx_infer as gi
import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
from jax.flatten_util import ravel_pytree
from kernellib.functional import matern_kernel
from scipy.optimize import minimize
from storms import LEAST, MOST
from surge import HERE

from geobench.tutorials.settings import read_settings


jax.config.update("jax_enable_x64", True)
CONFIG = read_settings(__file__)
PRIORS = CONFIG["priors"]
unit = lambda storms: (storms - LEAST) / (MOST - LEAST)


def runs():
    with np.load(HERE / "fits/storms.npz") as file:
        return {k: file[k] for k in file.files}


def kernel(a, b, log_length):
    return matern_kernel(a, b, 1.0, jnp.exp(log_length), CONFIG["smoothness"])


def evidence(K, y):
    return gi.gaussian_log_prob(
        jnp.zeros(len(y)), lx.MatrixLinearOperator(K, lx.positive_semidefinite_tag), y
    )


def prior(settings, kinds):
    return sum(
        -0.5 * jnp.sum(((settings[k] - PRIORS[kind][0]) / PRIORS[kind][1]) ** 2)
        for k, kind in kinds.items()
    )


def most_likely(loss, start):
    """The settings with the least loss, by L-BFGS, and that loss."""
    flat, back = ravel_pytree(start)
    step = jax.jit(jax.value_and_grad(lambda v: loss(back(v))))
    found = minimize(
        lambda v: [np.asarray(a, float) for a in step(v)],
        flat,
        jac=True,
        method="L-BFGS-B",
        options=dict(maxiter=CONFIG["steps"], ftol=1e-7),
    )
    return back(jnp.asarray(found.x)), float(found.fun)


def condition(K, across, prior_var, y):
    """Mean and variance of new values, from readings y with covariance K."""
    L = jnp.linalg.cholesky(K)
    half = jax.scipy.linalg.solve_triangular(L, across, lower=True)
    return half.T @ jax.scipy.linalg.solve_triangular(L, y, lower=True), prior_var - (
        half**2
    ).sum(0)


# ---- a GP for each point
ALONE = dict(length="log_length", size="log_size", shift="shift", noise="log_noise")


def fit_alone(X, Y):
    """Y is (storms, points) in units of the points' spread. They share all settings but the mean."""

    def loss(s):
        K = jnp.exp(2 * s["size"]) * kernel(X, X, s["length"]) + jnp.exp(
            2 * s["noise"]
        ) * jnp.eye(len(X))
        return -jax.vmap(lambda shift, y: evidence(K, y - shift), (0, 1))(
            s["shift"], Y
        ).sum() - prior(s, ALONE)

    return most_likely(
        loss,
        dict(
            length=jnp.zeros(X.shape[1]),
            size=jnp.array(0.0),
            shift=jnp.zeros(Y.shape[1]),
            noise=jnp.array(-4.0),
        ),
    )[0]


def predict_alone(s, X, Y, new):
    size = s["size"]

    def one(shift, y):
        K = jnp.exp(2 * size) * kernel(X, X, s["length"]) + jnp.exp(
            2 * s["noise"]
        ) * jnp.eye(len(X))
        mean, var = condition(
            K,
            jnp.exp(2 * size) * kernel(X, new, s["length"]),
            jnp.exp(2 * size),
            y - shift,
        )
        return shift + mean, var + jnp.exp(2 * s["noise"])

    return jax.jit(jax.vmap(one, (0, 1), 1))(s["shift"], Y)


# ---- a coarse and a fine simulator
TWO = dict(
    length="log_length",
    size="log_size",
    shift="shift",
    noise="log_noise",
    ratio="ratio",
    rest_length="log_length",
    rest_size="log_rest",
    rest_shift="shift",
)


def two_covariance(s, ratio, a, b, fine_a, fine_b):
    """Between runs at the storms a and b, for one point: `fine_a` is 1 for a fine run and 0 for a coarse one.

    It is the sum over two latent functions of w wᵀ ⊗ k, with the mixing matrix [[1, 0], [ratio, 1]].
    """
    left, right = jnp.where(fine_a, ratio, 1.0), jnp.where(fine_b, ratio, 1.0)
    both = left[:, None] * right * jnp.exp(2 * s["size"]) * kernel(a, b, s["length"])
    return both + (fine_a[:, None] * fine_b) * jnp.exp(2 * s["rest_size"]) * kernel(
        a, b, s["rest_length"]
    )


def two_mean(s, fine):
    return (
        s["shift"] * jnp.where(fine[:, None], s["ratio"], 1.0)
        + fine[:, None] * s["rest_shift"]
    )


def fit_two(X, Y, fine):
    """Each point has its own ratio and means; the points share the rest."""

    def loss(s):
        noise = jnp.exp(2 * s["noise"]) * jnp.eye(len(X))
        one = lambda ratio, y: evidence(
            two_covariance(s, ratio, X, X, fine, fine) + noise, y
        )
        return -jax.vmap(one, (0, 1))(s["ratio"], Y - two_mean(s, fine)).sum() - prior(
            s, TWO
        )

    P, zero = Y.shape[1], jnp.zeros(Y.shape[1])
    start = dict(
        length=jnp.zeros(X.shape[1]),
        size=jnp.array(0.0),
        shift=zero,
        noise=jnp.array(-4.0),
        ratio=jnp.ones(P),
        rest_length=jnp.zeros(X.shape[1]),
        rest_size=jnp.array(-1.5),
        rest_shift=zero,
    )
    return most_likely(loss, start)[0]


def predict_two(s, X, Y, fine, new, coarse_there=None):
    """The fine level at new storms; with `coarse_there`, (storms, points), also from the coarse run of the same storm."""
    M = len(new)
    noise = jnp.exp(2 * s["noise"])
    ask, kind = jnp.concatenate([new, new]), jnp.repeat(jnp.array([1.0, 0.0]), M)
    shift = two_mean(s, fine), two_mean(s, kind)

    def one(ratio, y, there, before, after):
        L = jnp.linalg.cholesky(
            two_covariance(s, ratio, X, X, fine, fine) + noise * jnp.eye(len(X))
        )
        half = jax.scipy.linalg.solve_triangular(
            L, two_covariance(s, ratio, X, ask, fine, kind), lower=True
        )
        mean = after + half.T @ jax.scipy.linalg.solve_triangular(
            L, y - before, lower=True
        )
        pair = jax.vmap(
            lambda x: two_covariance(
                s,
                ratio,
                x[None].repeat(2, 0),
                x[None].repeat(2, 0),
                kind[:: max(M, 1)],
                kind[:: max(M, 1)],
            )
        )(new)
        h = half.T.reshape(2, M, -1)
        pair = pair - jnp.einsum("amn,bmn->mab", h, h)
        m, v = mean[:M], pair[:, 0, 0]
        if coarse_there is not None:
            gain = pair[:, 0, 1] / (pair[:, 1, 1] + noise)
            m, v = m + gain * (there - mean[M:]), v - gain * pair[:, 0, 1]
        return m, v + noise

    there = jnp.zeros((M, Y.shape[1])) if coarse_there is None else coarse_there
    return jax.jit(jax.vmap(one, (0, 1, 1, 1, 1), 1))(s["ratio"], Y, there, *shift)


# ---- all points as sums of a few functions
def fit_latents(X, Y, count, same=False):
    """Y is (storms, points) without its mean. The mixing matrix is the first directions of the runs, orthogonal.

    Returns the mixing matrix, the settings and log p(Y). With `same`, all latent functions have the same lengths.
    """
    W = np.linalg.svd(Y, full_matrices=False)[2][:count].T
    T, rest = Y @ W, (Y**2).sum() - ((Y @ W) ** 2).sum()
    N, P = Y.shape

    def score(s):
        noise = jnp.exp(2 * s["noise"])
        one = lambda length, size, t: evidence(
            jnp.exp(2 * size) * kernel(X, X, length) + noise * jnp.eye(N), t
        )
        lengths = jnp.broadcast_to(s["length"], (count, X.shape[1]))
        return (
            jax.vmap(one, (0, 0, 1))(lengths, s["size"], T).sum()
            - 0.5 * N * (P - count) * jnp.log(2 * jnp.pi * noise)
            - 0.5 * rest / noise
        )

    def loss(s):
        return -score(s) - prior(s, dict(length="log_length"))

    start = dict(
        length=jnp.zeros((1 if same else count, X.shape[1])),
        size=jnp.log(jnp.asarray(T.std(0))),
        noise=jnp.log(jnp.sqrt(rest / N / P)) + 0.1,
    )
    s = most_likely(loss, start)[0]
    return W, s, float(score(s))


def predict_latents(W, s, X, Y, new):
    lengths, noise = (
        jnp.broadcast_to(s["length"], (W.shape[1], X.shape[1])),
        jnp.exp(2 * s["noise"]),
    )
    one = lambda length, size, t: condition(
        jnp.exp(2 * size) * kernel(X, X, length) + noise * jnp.eye(len(X)),
        jnp.exp(2 * size) * kernel(X, new, length),
        jnp.exp(2 * size),
        t,
    )
    mean, var = jax.jit(jax.vmap(one, (0, 0, 1), 1))(lengths, s["size"], Y @ W)
    return mean @ W.T, var @ (W.T**2) + noise


# ---- a broken gauge: one shared kernel, and a matrix that says how the points go together
def fit_shared(X, Y, seen, B):
    """Readings where `seen` is true, of (storms, points). The matrix B is given, and the lengths are learned."""
    storm, point = np.nonzero(seen)
    y = jnp.asarray(Y[storm, point])
    spread = jnp.sqrt(jnp.diag(B))[point]

    def loss(s):
        K = jnp.exp(2 * s["size"]) * B[point][:, point] * kernel(X, X, s["length"])[
            storm
        ][:, storm] + jnp.diag(jnp.exp(2 * s["noise"]) * spread**2)
        return -evidence(K, y) - prior(
            s, dict(length="log_length", size="log_size", noise="log_noise")
        )

    return most_likely(
        loss,
        dict(length=jnp.zeros(X.shape[1]), size=jnp.array(0.0), noise=jnp.array(-4.0)),
    )[0]


def predict_shared(s, X, Y, seen, B, new, target):
    storm, point = np.nonzero(seen)
    size, noise = jnp.exp(2 * s["size"]), jnp.exp(2 * s["noise"]) * jnp.diag(B)
    K = size * B[point][:, point] * kernel(X, X, s["length"])[storm][
        :, storm
    ] + jnp.diag(noise[point])
    mean, var = condition(
        K,
        size * B[point, target][:, None] * kernel(X, new, s["length"])[storm],
        size * B[target, target],
        jnp.asarray(Y[storm, point]),
    )
    return mean, var + noise[target]


def scores(truth, mean, var):
    """Typical error, log density and the share of 90 % ranges that hold, over all numbers."""
    off, sd = np.asarray(truth - mean), np.sqrt(np.asarray(var))
    return dict(
        rmse=float(np.sqrt((off**2).mean())),
        nats=float(
            (-0.5 * (off / sd) ** 2 - np.log(sd) - 0.5 * np.log(2 * np.pi)).mean()
        ),
        inside=float((np.abs(off) < 1.6449 * sd).mean()),
    )

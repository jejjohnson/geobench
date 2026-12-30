"""Winds and heights as GPs on a map. Everything that is known about them goes into one covariance matrix.

A map has readings in one long vector: the heights of all stations, then (u, v) of the first station, of the second one, …
Stations without a sounding are taken out of this vector. All maps share the settings, which are the most likely ones.

- `apart`: u and v have a GP each, with the same settings;
- `slope`: the wind is the slope of a hidden function (curl-free);
- `turned`: it is the slope turned by 90° (divergence-free);
- `both`: a sum of the two (Helmholtz);
- `mix`: height, u and v are mixes of three hidden functions with one kernel, and the matrix is learned (ICM);
- `balance`: the wind is the turned slope of the height, times g/f, plus a small rest of the kind `both`;
- `flat`: the same, with one Coriolis parameter for the whole map.
"""

import jax
import jax.numpy as jnp
import kernellib as kl
import numpy as np
from balloons import GRAVITY
from jax.flatten_util import ravel_pytree
from scipy.optimize import minimize

from geobench.tutorials.settings import read_settings


jax.config.update("jax_enable_x64", True)
CONFIG = read_settings(__file__)
START = {k: jnp.log(v) for k, v in CONFIG["start"].items()}
WINDS, HEIGHTS = ("apart", "slope", "turned", "both"), ("mix", "balance", "flat")
matern = lambda log_length: kl.Matern(nu=2.5, lengthscale=jnp.exp(log_length))


def rows(blocks):
    """(stations, stations, 2, 2) blocks as one matrix, with u and v of a station next to each other."""
    return blocks.transpose(0, 2, 1, 3).reshape(2 * blocks.shape[0], -1)


def field(kernel, log_size, log_length, x):
    """Covariance of a vector field that is made of slopes. `log_size` belongs to the wind, not to the hidden function."""
    return jnp.exp(2 * (log_size + log_length)) * rows(
        kernel(matern(log_length)).matrix_gram(x, x)
    )


def wind_covariance(kind, s, x):
    same = CONFIG["wind"] ** 2 * rows(
        jnp.broadcast_to(jnp.eye(2), (len(x), len(x), 2, 2))
    )
    if kind == "apart":
        return same + jnp.exp(2 * s["size"]) * rows(
            matern(s["length"])(x, x)[:, :, None, None] * jnp.eye(2)
        )
    first = dict(slope=kl.CurlFree, turned=kl.DivergenceFree, both=kl.DivergenceFree)[
        kind
    ]
    K = same + field(first, s["size"], s["length"], x)
    return (
        K + field(kl.CurlFree, s["other_size"], s["rest_length"], x)
        if kind == "both"
        else K
    )


def plane(x):
    """The height m + a·x + b·y and its two slopes, for the prior spreads of m, a and b: rows ordered as in kernellib."""
    N, one = len(x), jnp.ones((len(x), 1))
    spread = jnp.array([CONFIG["height"], CONFIG["slope"], CONFIG["slope"]])
    return (
        jnp.concatenate(
            [
                jnp.concatenate([one, x], 1),
                jnp.tile(jnp.array([[0.0, 1, 0]]), (N, 1)),
                jnp.tile(jnp.array([[0.0, 0, 1]]), (N, 1)),
            ]
        )
        * spread
    )


def turning(x, push):
    """The matrix that makes (height, u₁, v₁, u₂, …) of (height, ∂height/∂x, ∂height/∂y): u = -push ∂y, v = push ∂x."""
    N, n = len(x), jnp.arange(len(x))
    A = jnp.zeros((3 * N, 3 * N)).at[n, n].set(1.0)
    return A.at[N + 2 * n, 2 * N + n].set(-push).at[N + 2 * n + 1, N + n].set(push)


def full_covariance(kind, s, x, push):
    """Of heights and winds. `push` is g/f times the scale of the map, in m/s for a slope of 1 m in 1000 km."""
    N = len(x)
    if kind == "mix":
        L = jnp.zeros((3, 3)).at[jnp.tril_indices(3)].set(s["mixing"])
        output, station = (
            jnp.r_[jnp.zeros(N, int), jnp.tile(jnp.array([1, 2]), N)],
            jnp.r_[jnp.arange(N), jnp.repeat(jnp.arange(N), 2)],
        )
        flat = plane(x).at[N:].set(0.0)
        same = CONFIG["wind"] ** 2 * (output[:, None] == output) * (output > 0)
        return (
            (L @ L.T)[output][:, output]
            * matern(s["length"])(x, x)[station][:, station]
            + flat @ flat.T
            + same
        )
    if kind == "flat":
        push = jnp.full(N, push.mean())
    at, A = kl.derivative_inputs(x), turning(x, push)
    K = (
        A
        @ (
            jnp.exp(2 * s["height_size"])
            * kl.DerivativeIndexed(matern(s["length"]))(at, at)
            + plane(x) @ plane(x).T
        )
        @ A.T
    )
    rest = field(kl.DivergenceFree, s["rest_size"], s["rest_length"], x) + field(
        kl.CurlFree, s["other_size"], s["other_length"], x
    )
    return K.at[N:, N:].add(rest)


def covariance(kind, s, x, push):
    """The covariance of the readings, and the variances of their noise."""
    N = len(x)
    if kind in WINDS:
        return wind_covariance(kind, s, x), jnp.full(2 * N, jnp.exp(2 * s["noise"]))
    return full_covariance(kind, s, x, push), jnp.concatenate(
        [
            jnp.full(N, jnp.exp(2 * s["height_noise"])),
            jnp.full(2 * N, jnp.exp(2 * s["noise"])),
        ]
    )


def push_of(got):
    return jnp.asarray(GRAVITY / got["f"] * got["scale"] * 1e-6)


def readings(kind, got):
    """(maps, readings), nan where there is no sounding."""
    wind = got["wind"].reshape(len(got["wind"]), -1)
    return (
        wind
        if kind in WINDS
        else np.concatenate([got["height"] - CONFIG["usual"], wind], 1)
    )


def evidence(K, noise, Y):
    """log p of all maps. A missing reading becomes a row of its own, which has the variance 1 and the value 0."""
    there = jnp.isfinite(Y)

    def one(m, y):
        L = jnp.linalg.cholesky(
            jnp.where(m[:, None] & m, K, 0.0) + jnp.diag(jnp.where(m, noise, 1.0))
        )
        z = jax.scipy.linalg.solve_triangular(L, y, lower=True)
        return (
            -0.5 * z @ z
            - jnp.log(jnp.diag(L)).sum()
            - 0.5 * m.sum() * jnp.log(2 * jnp.pi)
        )

    return jax.vmap(one)(there, jnp.where(there, Y, 0.0)).sum()


def first_settings(kind, length):
    names = ["noise"]
    names += dict(
        both=["size", "rest_length", "other_size"],
        mix=["height_noise"],
        balance=[],
        flat=[],
    ).get(kind, ["size"])
    s = {k: START[k] for k in names} | dict(length=jnp.log(length))
    if kind == "mix":
        size, height = CONFIG["start"]["size"], CONFIG["start"]["height_size"]
        return s | dict(mixing=jnp.array([height, 0.0, size, 0.0, 0.0, size]))
    if kind in HEIGHTS:
        s |= {
            k: START[k]
            for k in (
                "height_size",
                "height_noise",
                "rest_size",
                "rest_length",
                "other_size",
            )
        } | dict(other_length=START["rest_length"])
    return s


def fit(kind, got):
    """The most likely settings for all maps of `got`, and log p."""
    x, push, Y = jnp.asarray(got["x"]), push_of(got), jnp.asarray(readings(kind, got))
    back = ravel_pytree(first_settings(kind, 1.0))[1]
    step = jax.jit(
        jax.value_and_grad(lambda v: -evidence(*covariance(kind, back(v), x, push), Y))
    )
    value = lambda v: [np.asarray(a, float) for a in step(v)]
    ends = [
        minimize(
            value,
            ravel_pytree(first_settings(kind, length))[0],
            jac=True,
            method="L-BFGS-B",
            options=dict(maxiter=CONFIG["steps"], ftol=CONFIG["tolerance"]),
        )
        for length in CONFIG["lengths"]
    ]
    found = min(ends, key=lambda end: end.fun)
    return back(jnp.asarray(found.x)), -float(found.fun)


def predict(K, noise, y, given, asked):
    """Mean and variance of the readings `asked` from the readings `given`, both as masks or indices."""
    gain = np.linalg.solve(
        K[given][:, given] + np.diag(noise[given]), K[given][:, asked]
    )
    return gain.T @ y[given], np.diag(K)[asked] + noise[asked] - (
        gain * K[given][:, asked]
    ).sum(0)

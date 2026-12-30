"""A GP for the index, and its forecasts.

The kernel is a swing that comes back after a few years and forgets its phase, plus red noise:
k(τ) = s² exp(−|τ|/ℓ) cos(2πτ/P) + s₂² exp(−|τ|/ℓ₂). `calm` uses it as it is. `season` multiplies it with a known factor for each
calendar month, c(t) k(t − t′) c(t′). Both have an unknown mean with a wide prior, and noise.
"""

import gaussx_infer as gi
import jax
import jax.numpy as jnp
import kernellib as kl
import lineax as lx
import numpy as np
from scipy.optimize import minimize

from geobench.tutorials.settings import read_settings


jax.config.update("jax_enable_x64", True)
CONFIG = read_settings(__file__)
NAMES = tuple(CONFIG["bounds"])
KINDS = ("calm", "season")


def kernel(s):
    """For the logarithms `s` of the settings, in the order of NAMES; times in years."""
    e = dict(zip(NAMES, jnp.exp(s), strict=True))
    swing = kl.Matern(
        nu=0.5, lengthscale=e["memory"], variance=e["swing"] ** 2
    ) * kl.Cosine(period=e["period"])
    return swing + kl.Matern(
        nu=0.5, lengthscale=e["slow_memory"], variance=e["slow"] ** 2
    )


def covariance(kind, s, record, first, count):
    """Of `count` months of the record from its month `first` on, with the unknown mean and the noise."""
    t = jnp.arange(count)[:, None] / 12
    c = (
        record.season[(record.month[0] + first + np.arange(count)) % 12]
        if kind == "season"
        else np.ones(count)
    )
    return (
        c[:, None] * kernel(s)(t, t) * c
        + CONFIG["middle"] ** 2
        + jnp.exp(2 * s[NAMES.index("noise")]) * jnp.eye(count)
    )


def fit(kind, record):
    """The best settings (their logarithms), and the evidence of the years 1900 to 1979."""
    first, y = int(np.flatnonzero(record.train)[0]), jnp.asarray(record.y[record.train])

    def evidence(s):
        A = covariance(kind, s, record, first, len(y))
        return gi.gaussian_log_prob(
            jnp.zeros(len(y)),
            lx.MatrixLinearOperator(A, lx.positive_semidefinite_tag),
            y,
        )

    slopes = jax.jit(jax.value_and_grad(lambda s: -evidence(s)))
    loss = lambda s: tuple(np.asarray(v, float) for v in slopes(s))
    firsts = [
        np.log([(CONFIG["start"] | {"slow_memory": m})[k] for k in NAMES])
        for m in CONFIG["slow_memories"]
    ]
    bounds, options = (
        [np.log(CONFIG["bounds"][k]) for k in NAMES],
        dict(maxiter=CONFIG["steps"]),
    )
    end = min(
        (
            minimize(
                loss, first, jac=True, method="L-BFGS-B", bounds=bounds, options=options
            )
            for first in firsts
        ),
        key=lambda e: e.fun,
    )
    return end.x, -float(end.fun)


def forecast(kind, s, record, starts, past, leads, y=None):
    """Mean (starts, leads) and covariance (starts, leads, leads) of the months after each start, in °C.

    A forecast sees the `past` months up to its start. Its weights and its covariance depend on the calendar month of the
    start only, so there are twelve solves for any number of starts, and of records `y` (..., months) in place of the real one.
    """
    y = record.y if y is None else y
    mean, C = (
        np.zeros((*y.shape[:-1], len(starts), leads)),
        np.zeros((len(starts), leads, leads)),
    )
    for m in range(12):
        same = np.flatnonzero(record.month[starts] == m)
        if len(same):
            A = np.asarray(
                covariance(kind, s, record, starts[same[0]] + 1 - past, past + leads)
            )
            W = np.linalg.solve(A[:past, :past], A[:past, past:])
            mean[..., same, :] = (
                y[..., starts[same][:, None] + np.arange(1 - past, 1)] @ W
            )
            C[same] = A[past:, past:] - A[past:, :past] @ W
    return mean, C

"""The harbour, and a sum of swings of the bay as a Gaussian process."""

from pathlib import Path

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


jax.config.update("jax_enable_x64", True)
HERE = Path(__file__).parent
ARRIVAL = CONFIG["arrival"]  # hours after the first reading
SEEN, HIDDEN = CONFIG["seen"], CONFIG["hidden"]  # readings, one every six minutes
# readings between two windows, and windows for each tsunami
EVERY, WINDOWS = CONFIG["every"], CONFIG["windows"]
PRIOR = CONFIG["prior"]  # (median, spread of the logarithm): minutes, cm, hours, cm
SWINGS = CONFIG["swings"]
# cm and hours: what the tide table and the weather leave over, a smooth curve
SLOW = CONFIG["slow"]


def windows():
    """(tsunami, hours since it came, readings that we fit, the next readings), in cm above the tide."""
    z = np.load(HERE / "data/harbour.npz")
    out = []
    for name, arrival in ARRIVAL.items():
        y = z[f"{name}_level"] - z[f"{name}_tide"]
        for k in range(WINDOWS):
            a = round(10 * (arrival + 1)) + k * EVERY
            out.append(
                (
                    name,
                    a / 10 - arrival,
                    y[a : a + SEEN],
                    y[a + SEEN : a + SEEN + HIDDEN],
                )
            )
    return out


def start(key, swings=SWINGS):
    """A start is a draw from the prior. Every swing has its own period and size."""
    keys = jr.split(key, len(PRIOR))
    many = dict(period=(swings,), size=(swings,), memory=(), noise=())
    return {
        k: jnp.log(m) + s * jr.normal(q, many[k])
        for q, (k, (m, s)) in zip(keys, PRIOR.items(), strict=True)
    }


def swing(d, p):
    """What two readings share, `d` hours apart: swings that forget, on a slow curve."""
    d = abs(d)
    p = {k: jnp.exp(v) for k, v in p.items()}
    return jnp.exp(-d / p["memory"]) * (
        p["size"] ** 2 * jnp.cos(2 * jnp.pi * 60 * d[..., None] / p["period"])
    ).sum(-1) + SLOW[0] ** 2 * jnp.exp(-0.5 * (d / SLOW[1]) ** 2)


def log_prior(p):
    return sum(
        jnp.sum(
            -0.5 * ((p[k] - jnp.log(m)) / s) ** 2 - jnp.log(s * jnp.sqrt(2 * jnp.pi))
        )
        for k, (m, s) in PRIOR.items()
    )


def log_evidence(p, t, y):
    K = swing(t[:, None] - t, p) + jnp.exp(2 * p["noise"]) * jnp.eye(len(t))
    L = jnp.linalg.cholesky(K)
    a = jax.scipy.linalg.solve_triangular(L, y, lower=True)
    return (
        -0.5 * a @ a - jnp.log(jnp.diag(L)).sum() - 0.5 * len(t) * jnp.log(2 * jnp.pi)
    )


def log_joint(p, t, y):
    """What `ensemble_map` asks for: the evidence and the prior, in the logarithms of the settings."""
    return log_evidence(p, t, y), log_prior(p)


def predict(p, t, y, new):
    """Mean and variance of new readings."""
    K = swing(t[:, None] - t, p) + jnp.exp(2 * p["noise"]) * jnp.eye(len(t))
    k = swing(new[:, None] - t, p)
    A = jnp.linalg.solve(K, k.T)
    return y @ A, swing(jnp.zeros(()), p) + jnp.exp(2 * p["noise"]) - (k.T * A).sum(0)

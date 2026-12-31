"""A rival for the place of the next quake: a map of the ones so far. Each of them leaves a cloud of the same size that never fades, and there's an even floor."""

import jax
import jax.numpy as jnp
import numpy as np
from etas import AREA, CONFIG
from scipy.optimize import minimize


MIDDLE, WIDTH = np.array(list(CONFIG["past_map"].values())).T


def log_density(q, data):
    """The logarithm of the density of the place of each quake, given the ones before it [1/km²]."""
    near, rho, floor = jnp.exp(q[0]) ** 2, jnp.exp(q[1]), jnp.exp(q[2])
    past = (data.time[:, None] > data.time[None]) & data.real
    far = ((data.place[:, None] - data.place[None]) ** 2).sum(-1)
    each = rho / (jnp.pi * near) * (1 + far / near) ** (-1 - rho)
    edge = (data.edge**2).sum(-1)
    share = -jnp.expm1(-rho * jnp.log1p(edge / near)).mean(1)
    top = floor / AREA + jnp.where(past, each, 0.0).sum(1)
    return jnp.log(top / (floor + jnp.where(past, share, 0.0).sum(1)))


def fitted_map(data):
    @jax.jit
    @jax.value_and_grad
    def loss(q):
        prior = 0.5 * (((q - MIDDLE) / WIDTH) ** 2).sum()
        return prior - jnp.where(data.counts, log_density(q, data), 0.0).sum()

    return minimize(lambda q: [np.asarray(v) for v in loss(q)], MIDDLE, jac=True).x

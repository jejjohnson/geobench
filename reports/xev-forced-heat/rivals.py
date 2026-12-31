"""Other priors on the curve of the location, for the pages of this chapter: a law that stands still, a line in time, a Gaussian process round a line. And Madrid's record."""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from maps import YEARS, cell_of
from node import LEVEL, SPAN
from weigh import HERE

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
MAXIMA = HERE.parent / "xev-iberia-space-maxima/fits/maxima.npz"
DECADES = (SPAN - (YEARS[0] + YEARS[-1]) / 2) / 10


def record(place=CONFIG["place"]):
    """The hottest day of each year in the cell of a place, °C."""
    return np.load(MAXIMA)["maxima"][:, cell_of(place)].astype(float)


def levels(key, many):
    return LEVEL + CONFIG["reach"] * jax.random.normal(key, (many, 1))


@partial(jax.jit, static_argnames="many")
def still(key, many):
    """The same location in every year."""
    return (levels(key, many) + jnp.zeros(len(SPAN))).astype(jnp.float32)


@partial(jax.jit, static_argnames="many")
def line(key, many):
    """A level in the middle of the record, and a slope."""
    a, b = jax.random.split(key)
    lean = CONFIG["slope"] * jax.random.normal(b, (many, 1))
    return (levels(a, many) + lean * jnp.asarray(DECADES)).astype(jnp.float32)


@partial(jax.jit, static_argnames="many")
def smooth(key, many):
    """The line, and a Matérn-5/2 process round it."""
    asked = CONFIG["process"]
    a, b, c, d = jax.random.split(key, 4)
    blocks = asked["lengths"]
    log_ell = jnp.log(asked["length"][0]) + asked["length"][1] * jax.random.normal(
        b, (blocks,)
    )
    apart = jnp.abs(SPAN[:, None] - SPAN[None]) * jnp.sqrt(5.0)

    def block(asked_of):
        log_ell, key = asked_of
        r = apart / jnp.exp(log_ell)
        k = (1 + r + r**2 / 3) * jnp.exp(-r) + 1e-8 * jnp.eye(len(SPAN))
        z = jax.random.normal(key, (many // blocks, len(SPAN)))
        return (z @ jnp.linalg.cholesky(k).T).astype(jnp.float32)

    wave = jax.lax.map(block, (log_ell, jax.random.split(c, blocks)))
    size = asked["size"] * jnp.abs(jax.random.normal(d, (many, 1)))
    wave = (size * wave.reshape(many, -1)).astype(jnp.float32)
    return line(a, many) + wave

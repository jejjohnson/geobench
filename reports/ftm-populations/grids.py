"""The posterior of the law of the leaks on a grid of its middle and its spread, so that
thousands of records can be fitted in a minute."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.stats import norm
from machine import log_read, log_share, share

from geobench.tutorials.settings import read_settings


class Cells(NamedTuple):
    """The cells of a grid."""

    mu: jax.Array  # the middle of ln(rate / (kg/h))
    spread: jax.Array  # the logarithm of its spread
    width: jax.Array  # of a cell, along each


def cells(name):
    """One of the grids in the settings."""
    axes = [np.linspace(a, b, int(n)) for a, b, n in read_settings(__file__)[name]]
    mu, spread = (jnp.asarray(v).ravel() for v in np.meshgrid(*axes, indexing="ij"))
    return Cells(mu, spread, jnp.array([v[1] - v[0] for v in axes]))


def log_sizes(grid, eye, logs, wind, real, read=log_read):
    """ln of the density of all readings and of being seen, for each cell. `real` is False
    where a place of the record is empty."""

    def one(args):
        mu, spread = args
        each = read(eye, mu, jnp.exp(spread), logs, wind)
        return jnp.where(real, each, 0.0).sum()

    return jax.lax.map(one, (grid.mu, grid.spread), batch_size=256)


def log_prior(grid, priors):
    return norm.logpdf(grid.mu, *priors["mu"]) + norm.logpdf(
        grid.spread, *priors["spread"]
    )


def looked(grid, eye, wind, hours):
    """Hours of flight, each times the share of the leaks that it sees, for each cell."""
    sigma = jnp.exp(grid.spread)[:, None]
    return share(eye, grid.mu[:, None], sigma, wind) @ hours


def log_seen(grid, eye, wind, count):
    """Σ n ln p̄(u) over some winds, each with so many plumes, for each cell."""
    sigma = jnp.exp(grid.spread)[:, None]
    return log_share(eye, grid.mu[:, None], sigma, wind) @ count


def draw(grid, key, log_density, n):
    """Draws of the middle and the spread, spread evenly in their cells."""
    k1, k2 = jax.random.split(key)
    cell = jax.random.categorical(k1, log_density, shape=(n,))
    shift = (jax.random.uniform(k2, (2, n)) - 0.5) * grid.width[:, None]
    return grid.mu[cell] + shift[0], grid.spread[cell] + shift[1], cell

"""What the pages of chapter 6 share: the record and the law of chapter 4's report, and a maximum-likelihood fit that runs on thousands of records at once."""

from pathlib import Path

import jax
import jax.numpy as jnp
from pyrox_xtreme.primitives import gev_log_prob

from geobench.tutorials.settings import read_settings


HERE = Path(__file__).parent
CONFIG = read_settings(__file__)


def loss(v, y, w=1.0):
    """−log p(y | θ) with θ = (μ, log σ, ξ), and infinity where no maximum can be."""
    total = -(w * gev_log_prob(y, v[0], jnp.exp(v[1]), v[2])).sum()
    return jnp.where(v[2] > CONFIG["lowest_shape"], total, jnp.inf)


def gumbel_start(y):
    """The Gumbel with the mean and the standard deviation of the record: it allows every value."""
    scale = y.std() * jnp.sqrt(6.0) / jnp.pi
    return jnp.array([y.mean() - jnp.euler_gamma * scale, jnp.log(scale), 0.0])


def newton_step(v, y, w=1.0):
    """One step to the top: Newton's, with every curvature made positive, and as long as the likelihood allows."""
    g, bend = jax.grad(loss)(v, y, w), jax.hessian(loss)(v, y, w)
    size, turn = jnp.linalg.eigh(bend)
    step = -turn @ (
        (turn.T @ g) / jnp.maximum(jnp.abs(size), CONFIG["least_curvature"])
    )
    lengths = jnp.append(0.5 ** jnp.arange(CONFIG["halvings"]), 0.0)
    tried = v + lengths[:, None] * step
    found = jax.vmap(lambda u: loss(u, y, w))(tried)
    return tried[jnp.argmin(jnp.where(jnp.isfinite(found), found, jnp.inf))]


def climb(y, w=1.0):
    """The most likely (μ, log σ, ξ) of one record, its covariance, and whether the top is a real one."""
    v = jax.lax.fori_loop(
        0, CONFIG["steps"], lambda _, v: newton_step(v, y, w), gumbel_start(y)
    )
    g, bend = jax.grad(loss)(v, y, w), jax.hessian(loss)(v, y, w)
    top = (jnp.abs(g).max() < CONFIG["flat"]) & (jnp.linalg.eigvalsh(bend)[0] > 0)
    return v, jnp.linalg.inv(bend), top


climb_all = jax.jit(jax.vmap(climb))

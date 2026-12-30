"""The best fit of a model with a dozen unknowns, and draws of its posterior round it."""

import jax
import jax.numpy as jnp
import numpy as np
from jax.flatten_util import ravel_pytree
from scipy import optimize

from geobench.tutorials.settings import read_settings
from geobench.tutorials.weighted import weighted_draws

CONFIG = read_settings(__file__)


def best_fit(loss, start, *data):
    """The unknowns with the smallest `loss`, a jitted value and gradient of a flat vector."""
    found = optimize.minimize(
        lambda x: tuple(np.asarray(v, float) for v in loss(x, *data)),
        start,
        jac=True,
        method="L-BFGS-B",
        options=dict(maxiter=CONFIG["steps"], ftol=CONFIG["ftol"], gtol=CONFIG["gtol"]),
    )
    return found.x, float(found.fun)


def posterior(logp, start, rng):
    """Draws from exp(logp) by name, the best fit, and how many draws they're worth."""
    x0, by_name = ravel_pytree(start)

    def loss(x):
        return -logp(by_name(x))

    x, _ = best_fit(jax.jit(jax.value_and_grad(loss)), x0)
    curve = np.asarray(jax.jit(jax.hessian(loss))(x))
    many = jax.jit(
        lambda points: -jax.lax.map(loss, points, batch_size=CONFIG["batch"])
    )
    kept, worth = weighted_draws(
        lambda points: many(jnp.asarray(points)),
        x,
        np.linalg.inv(0.5 * (curve + curve.T)),
        rng,
        proposed=CONFIG["proposed"],
        kept=CONFIG["draws"],
        tails=CONFIG["tails"],
        widen=CONFIG["widen"],
        least=CONFIG["least"],
    )
    draws = {k: np.asarray(v) for k, v in jax.vmap(by_name)(jnp.asarray(kept)).items()}
    return draws, by_name(jnp.asarray(x)), worth

"""The emulator, a GP for a number that a run gives, and the rules that choose the next run.

Runs are kept in tables with free rows at the end, so that JAX compiles everything once: a free row has the variance 1
and the value 0, and is far from everything else.
"""

import jax
import jax.numpy as jnp
import kernellib as kl
import numpy as np
from jax.scipy.linalg import cho_solve, solve_triangular
from jax.scipy.stats import norm
from scipy.optimize import minimize

from geobench.tutorials.settings import read_settings


jax.config.update("jax_enable_x64", True)
CONFIG = read_settings(__file__)
PRIORS = {k: jnp.asarray(v, float) for k, v in CONFIG["priors"].items()}


def kernel(s):
    return kl.Matern(
        nu=CONFIG["smoothness"],
        lengthscale=jnp.exp(s["length"]),
        variance=jnp.exp(2 * s["size"]),
    )


def factor(s, X, there):
    """Cholesky factor of the covariance of the runs that are there."""
    return jnp.linalg.cholesky(
        jnp.where(there[:, None] & there, kernel(s)(X, X), 0.0)
        + jnp.diag(jnp.where(there, jnp.exp(2 * s["noise"]), 1.0))
    )


def loss(s, X, y, there):
    """-log p(y) - log p(settings), up to a constant. The values y are standardised, and their mean has a prior of its own."""
    z = solve_triangular(
        factor(s, X, there), jnp.where(there, y - s["mean"], 0.0), lower=True
    )
    fit = (
        0.5 * z @ z
        + jnp.where(there, jnp.log(jnp.diag(factor(s, X, there))), 0.0).sum()
    )
    return fit + sum(
        0.5 * jnp.sum(((s[k] - m) / w) ** 2) for k, (m, w) in PRIORS.items()
    )


START = {k: (jnp.full(4, v[0]) if k == "length" else v[0]) for k, v in PRIORS.items()}
FLAT, BACK = jax.flatten_util.ravel_pytree(START)
_slope = jax.jit(jax.value_and_grad(lambda flat, *runs: loss(BACK(flat), *runs)))


def fit(X, y, there, start=FLAT):
    """The most likely settings, as one vector."""
    value = lambda v: [np.asarray(a, float) for a in _slope(v, X, y, there)]
    return jnp.asarray(
        minimize(
            value,
            np.asarray(start),
            jac=True,
            method="L-BFGS-B",
            options=dict(maxiter=CONFIG["steps"]),
        ).x
    )


def predict(flat, X, y, there, new):
    """Mean and standard deviation of the function at new places."""
    s = BACK(flat)
    L, across = factor(s, X, there), jnp.where(there[:, None], kernel(s)(X, new), 0.0)
    half = solve_triangular(L, across, lower=True)
    mean = s["mean"] + half.T @ solve_triangular(
        L, jnp.where(there, y - s["mean"], 0.0), lower=True
    )
    return mean, jnp.sqrt(jnp.maximum(jnp.exp(2 * s["size"]) - (half**2).sum(0), 1e-12))


def path(flat, X, y, there, new, key):
    """One draw of the function at new places, by Matheron's rule on random waves."""
    s, (one, two) = BACK(flat), jax.random.split(key)
    basis = dict(
        zip(
            ("variance", "lengthscale", "omega", "phase", "weights"),
            kl.draw_rff_cosine_basis(
                kernel(s),
                one,
                n_paths=1,
                n_features=CONFIG["waves"],
                in_features=X.shape[1],
            ),
            strict=True,
        )
    )
    prior = lambda at: kl.evaluate_rff_cosine_paths(at, **basis)[0]
    noise = jnp.exp(s["noise"]) * jax.random.normal(two, y.shape)
    weights = cho_solve(
        (factor(s, X, there), True),
        jnp.where(there, y - s["mean"] - prior(X) - noise, 0.0),
    )
    return (
        s["mean"]
        + prior(new)
        + jnp.where(there[:, None], kernel(s)(X, new), 0.0).T @ weights
    )


# ---- the rules: the larger, the better, for a function that should be small
def improvement(mean, sd, best):
    """Expected improvement on the best value so far."""
    z = (best - mean) / sd
    return (best - mean) * norm.cdf(z) + sd * norm.pdf(z)


def bound(mean, sd, best):
    """The lower confidence bound, with a minus."""
    return CONFIG["sure"] * sd - mean


def doubt(mean, sd, best):
    return sd

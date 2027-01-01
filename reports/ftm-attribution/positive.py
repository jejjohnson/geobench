"""Rates that stay above zero: plumax's log-normal solve, and the same solve
repeated."""

import jax
import jax.numpy as jnp
import numpy as np
from plumax.lagrangian import linear_gaussian_inversion, lognormal_inversion


@jax.jit
def one_step(matrix, y, middle, spread):
    """plumax's `lognormal_inversion`: one straight line, drawn at what we expected."""
    count = matrix.shape[1]
    return lognormal_inversion(
        matrix,
        y,
        prior_mean=jnp.full(count, middle),
        prior_log_cov=jnp.eye(count) * spread**2,
        obs_variance=jnp.ones(len(y)),
    ).mean


@jax.jit
def _step(matrix, y, delta, middle, spread):
    count = matrix.shape[1]
    rates = middle * jnp.exp(delta)
    slope = matrix * rates
    solved = linear_gaussian_inversion(
        slope,
        y - matrix @ rates + slope @ delta,
        prior_mean=jnp.zeros(count),
        prior_cov=jnp.eye(count) * spread**2,
        obs_variance=jnp.ones(len(y)),
    )
    return solved.mean, solved.covariance


def repeated(matrix, y, middle, spread, steps, largest):
    """The same, with the line drawn again at each new answer (Gauss-Newton).

    With q = q_a exp(δ) and J_k = H diag(q_k), each step solves the linear problem
        y − H q_k + J_k δ_k = J_k δ + ε,   δ ~ N(0, σ²)
    and moves no logarithm further than `largest`. `plumax.coupled.solve_coupled` finds
    such an answer too, but not the steps, which the page shows.

    Returns:
        the rates, the covariance of δ there, and the rates after every step.
    """
    delta, path = jnp.zeros(matrix.shape[1]), []
    for _ in range(steps):
        target, covariance = _step(matrix, y, delta, middle, spread)
        move = jnp.clip(target - delta, -largest, largest)
        delta = delta + move
        path.append(np.asarray(middle * jnp.exp(delta)))
        if jnp.abs(move).max() < 1e-3:
            break
    return path[-1], np.asarray(covariance), path

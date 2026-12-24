"""The noise of a cycled Kalman filter, learned from its misfits by the gradient of a
whole run, in JAX, as the knowledge base's notation states it.

JAX is imported inside the function, so this module loads in every environment; the
strategy runs in the ``libraries`` one.
"""

from __future__ import annotations

import numpy as np
from jaxtyping import Bool, Float, Int
from scipy import optimize

from geobench.kb.backends.numpy.cycling import SectionModel


def noise_from_misfits(
    observed: Float[np.ndarray, "run time visit"],
    visited: Int[np.ndarray, "run time visit"],
    learned: Bool[np.ndarray, "run time"],
    model: SectionModel,
    prior_precision: Float[np.ndarray, "cell cell"],
    start: Float[np.ndarray, "run cell cell"],
    first_guess: Float[np.ndarray, " run"],
    steps: int,
    slope: float,
) -> Float[np.ndarray, "run cell"]:
    """The noise of each box under which the readings were most probable.

    σ̂ = σ₀ exp(θ̂),
    θ̂ = argmin ½ Σ_t (r_tᵀ Σ_{y,t}⁻¹ r_t + log|2π Σ_{y,t}|) + ½ θᵀ Λ θ

    The runs share no unknown, so the sum of their costs is searched at once, by a
    limited-memory BFGS: its minimum is each run's own.

    Args:
        observed: y, about the model's mean   [value].
        visited: a, the boxes they were read in.
        learned: The cycles whose misfits count.
        model: The filter's model.
        prior_precision: Λ, of θ.
        start: P before the first cycle   [value²].
        first_guess: σ₀, of every box of a run   [value].
        steps: The most steps of the search.
        slope: It stops where no slope of the cost is steeper than this.

    Raises:
        RuntimeError: If the search does not get there.
    """
    import jax
    import jax.numpy as jnp

    runs, cells = len(observed), len(prior_precision)

    def cost(theta, readings, boxes, counts, covariance, guess):
        # Σ_η = diag(σ) C diag(σ), σ = σ₀ exp(θ)
        sigma = guess * jnp.exp(theta)
        model_noise = sigma[:, None] * model.correlation * sigma

        def cycle(belief, record):
            mean, covariance = belief
            data, at, count = record
            # μ_t = φ μ, P_t = φ² P + Σ_η
            mean = model.memory * mean
            covariance = model.memory**2 * covariance + model_noise
            # r_t = y_t − μ_t[a_t], Σ_y = P_t[a_t, a_t] + σ_ε² I, before their use
            misfit = data - mean[at]
            cross = covariance[:, at]
            expected = cross[at] + model.noise_variance * jnp.eye(data.size)
            factor = jnp.linalg.cholesky(expected)
            white = jax.scipy.linalg.solve_triangular(factor, misfit, lower=True)
            half = jax.scipy.linalg.solve_triangular(factor, cross.T, lower=True)
            log_det = 2.0 * jnp.sum(jnp.log(jnp.diagonal(factor)))
            # −log 𝒩(r_t; 0, Σ_y)
            surprise = 0.5 * (white @ white + log_det + data.size * jnp.log(2 * jnp.pi))
            after = (mean + half.T @ white, covariance - half.T @ half)
            return after, count * surprise

        belief = (jnp.zeros(cells), covariance)
        _, surprise = jax.lax.scan(cycle, belief, (readings, boxes, counts))
        return jnp.sum(surprise) + 0.5 * theta @ prior_precision @ theta

    @jax.jit
    def value_and_slope(theta):
        given = (observed, visited, learned.astype(float), start, first_guess)
        costs, slopes = jax.vmap(jax.value_and_grad(cost))(theta, *given)
        return jnp.sum(costs), slopes

    def function(flat):
        total, slopes = value_and_slope(flat.reshape(runs, cells))
        return float(total), np.asarray(slopes).ravel()

    with jax.enable_x64(True):
        found = optimize.minimize(
            function,
            np.zeros(runs * cells),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": steps, "maxfun": 2 * steps, "gtol": slope, "ftol": 0.0},
        )
    if np.abs(found.jac).max() > slope:
        raise RuntimeError(f"the search for the noise stopped early: {found.message}")
    return first_guess[:, None] * np.exp(found.x.reshape(runs, cells))

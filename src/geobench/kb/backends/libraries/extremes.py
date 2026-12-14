"""Posterior sampling of a generalised extreme value fit whose location moves with a
covariate, in NumPyro as the knowledge base's notation states it.

NumPyro and JAX are imported inside the functions, so this module loads in every
environment; the strategy runs in the ``libraries`` one.
"""

from __future__ import annotations

import functools
from collections.abc import Mapping
from typing import Any

import numpy as np
from jaxtyping import Float


def _gev_model(maxima: Any, covariate: Any, priors: Any) -> None:
    import jax.numpy as jnp
    import numpyro
    import numpyro.distributions as dist

    # μ₀ ~ 𝒩(0, s₀²), μ₁ ~ 𝒩(0, s₁²), σ ~ HalfNormal(s_σ), ξ ~ 𝒩(0, s_ξ²): the
    # scales s come from the caller, in the units of the maxima
    location = numpyro.sample("location", dist.Normal(0.0, priors[0]))
    slope = numpyro.sample("slope", dist.Normal(0.0, priors[1]))
    scale = numpyro.sample("scale", dist.HalfNormal(priors[2]))
    shape = numpyro.sample("shape", dist.Normal(0.0, priors[3]))
    # z = (x − μ₀ − μ₁ u) / σ,  t = 1 + ξ z
    standardised = (maxima - location - slope * covariate) / scale
    product = shape * standardised
    inside = product > -1.0
    # log t = log1p(ξ z), and log t / ξ → z as ξ → 0
    log_support = jnp.log1p(jnp.where(inside, product, 0.0))
    reduced = log_support / shape
    # log g = −log σ − (1 + 1/ξ) log t − t^(−1/ξ)
    #       = −log σ − log t − log t / ξ − e^(−log t / ξ)
    log_density = -jnp.log(scale) - log_support - reduced - jnp.exp(-reduced)
    numpyro.factor("maxima", jnp.sum(jnp.where(inside, log_density, -jnp.inf)))


@functools.lru_cache
def _sampler(draws: int, steps: int) -> Any:
    from numpyro.infer import HMC, MCMC

    # kept, so that the records of a run reuse one compiled sampler
    return MCMC(
        HMC(_gev_model, num_steps=steps, trajectory_length=None),
        num_warmup=draws // 4,
        num_samples=draws,
        progress_bar=False,
        jit_model_args=True,
    )


def posterior_sampling(
    maxima: Float[np.ndarray, " year"],
    covariate: Float[np.ndarray, " year"],
    draws: int,
    steps: int,
    seed: int,
    priors: Mapping[str, float],
) -> Float[np.ndarray, "draw param"]:
    """K draws of θ = (μ₀, μ₁, σ, ξ) from p(θ | x) ∝ p(θ) Π_i g(x_i; μ₀ + μ₁ u_i, σ, ξ).

    The sampler is HMC with L leapfrog steps a draw and K / 4 draws of warm-up, as the
    knowledge base's notation states it; g is the GEV density.

    Args:
        maxima: x, one maximum a year   [value].
        covariate: u, the covariate of each year   [covariate].
        draws: K.
        steps: L.
        seed: The sampler's seed.
        priors: The prior scales: ``location`` s₀ and ``slope`` s₁ of the normal
            priors on μ₀ and μ₁, ``scale`` s_σ of the half-normal on σ, and
            ``shape`` s_ξ of the normal on ξ, in the units of the maxima.

    Returns:
        K draws of (μ₀, μ₁, σ, ξ).
    """
    import jax

    sampler = _sampler(draws, steps)
    # a start inside the support, in the sampler's unconstrained space (log σ)
    start = {
        "location": float(np.mean(maxima)),
        "slope": 0.0,
        "scale": float(np.log(np.std(maxima))),
        "shape": 0.01,
    }
    names = ("location", "slope", "scale", "shape")
    scales = np.array([priors[name] for name in names])
    key = jax.random.PRNGKey(seed)
    sampler.run(key, maxima, covariate, scales, init_params=start)
    samples = sampler.get_samples()
    return np.column_stack([np.asarray(samples[name]) for name in names])

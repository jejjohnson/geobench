"""The thinned marked point process, in NumPyro as the knowledge base's notation states
it: a facility's emissions seen only where the detection curve says they would be.

NumPyro and JAX are imported inside the functions, so this module loads in every
environment; the strategy runs in the ``libraries`` one.
"""

from __future__ import annotations

import functools
from typing import Any

import numpy as np
from jaxtyping import Float


# Gauss–Hermite nodes for the mark an unseen overpass could have had: ∫ f(q) LogN(q) dq.
QUADRATURE_NODES = 24


def _model(
    detected: Any, rates: Any, speeds: Any, curve: Any, nodes: Any, weights: Any
) -> None:
    import jax.numpy as jnp
    import numpyro
    import numpyro.distributions as dist

    # π: the share of overpasses during which the facility emits
    on = numpyro.sample("on", dist.Beta(1.0, 1.0))
    # log q ~ 𝒩(μ, σ²): the marks, the rates while it emits
    location = numpyro.sample("location", dist.Normal(4.0, 2.0))
    scale = numpyro.sample("scale", dist.HalfNormal(1.0))

    def seen(rate: Any, speed: Any) -> Any:
        # P_d(q / U) = σ(β₀ + β₁ log(q / U))
        return 1.0 / (1.0 + jnp.exp(-(curve[0] + curve[1] * jnp.log(rate / speed))))

    # --- a seen plume: on, this rate, and seen ---
    safe_rates = jnp.where(detected > 0, rates, 1.0)
    log_mark = dist.LogNormal(location, scale).log_prob(safe_rates)
    log_seen = jnp.log(on) + log_mark + jnp.log(seen(safe_rates, speeds))
    # --- no plume: off, or on with a rate the instrument missed ---
    # ∫ (1 − P_d(q / U)) LogN(q; μ, σ) dq
    #   = Σ_k w_k (1 − P_d(exp(μ + √2 σ x_k) / U)) / √π
    marks = jnp.exp(location + jnp.sqrt(2.0) * scale * nodes)
    missed = 1.0 - seen(marks[None, :], speeds[:, None])
    missed_share = jnp.sum(weights * missed, axis=1) / jnp.sqrt(jnp.pi)
    log_unseen = jnp.log((1.0 - on) + on * missed_share)
    log_likelihood = jnp.where(detected > 0, log_seen, log_unseen)
    numpyro.factor("overpasses", jnp.sum(log_likelihood))
    # E[Q] = π E[q] = π exp(μ + σ² / 2)
    numpyro.deterministic("total", on * jnp.exp(location + scale**2 / 2.0))


@functools.lru_cache
def _sampler(draws: int, warmup: int) -> Any:
    from numpyro.infer import MCMC, NUTS

    # kept, so that the years of a run reuse one compiled sampler
    return MCMC(
        NUTS(_model),
        num_warmup=warmup,
        num_samples=draws,
        progress_bar=False,
        jit_model_args=True,
    )


def thinned_marked_point_process(
    detected: Float[np.ndarray, " overpass"],
    rates: Float[np.ndarray, " overpass"],
    speeds: Float[np.ndarray, " overpass"],
    detection_curve: Float[np.ndarray, " param"],
    draws: int,
    warmup: int,
    seed: int,
) -> Float[np.ndarray, " draw"]:
    """Draws of a facility's mean emission rate from the seen and the unseen overpasses.

    p(d_i = 1 | q_i, U_i) = P_d(q_i / U_i);  E[Q] = π E[q], with π the share of
    overpasses during which it emits and q ~ LogNormal(μ, σ) its rate then.

    Algorithm:
        1. A seen overpass contributes π LogN(q_i; μ, σ) P_d(q_i / U_i).
        2. An unseen one contributes (1 − π) + π ∫ (1 − P_d(q / U_i)) LogN(q; μ, σ) dq,
           the integral by Gauss–Hermite quadrature.
        3. Sample (π, μ, σ) by NUTS and return π exp(μ + σ² / 2) for each draw.

    Args:
        detected: d, 1 where an overpass saw a plume.
        rates: q, the rate of each seen plume (anything where none was seen)
            [kg h⁻¹].
        speeds: U, the wind of each overpass   [m s⁻¹].
        detection_curve: β = (β₀, β₁) of P_d(r) = σ(β₀ + β₁ log r), r in
            kg h⁻¹ / (m s⁻¹).
        draws: K, the draws kept.
        warmup: Draws spent adapting the sampler first.
        seed: The sampler's seed.

    Returns:
        K draws of E[Q]   [kg h⁻¹].
    """
    import jax

    nodes, weights = np.polynomial.hermite.hermgauss(QUADRATURE_NODES)
    sampler = _sampler(draws, warmup)
    sampler.run(
        jax.random.PRNGKey(seed),
        detected,
        rates,
        speeds,
        detection_curve,
        nodes,
        weights,
    )
    return np.asarray(sampler.get_samples()["total"])

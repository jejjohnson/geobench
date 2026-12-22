"""Draws of a hidden path given Poisson counts: by Hamiltonian Monte Carlo on the kicks
that drive it, in NumPyro, and by smoothing noisy copies of it, in JAX, as the knowledge
base's notation states them.

NumPyro and JAX are imported inside the functions, so this module loads in every
environment; the strategies run in the ``libraries`` one.
"""

from __future__ import annotations

import dataclasses
import functools
from typing import Any

import numpy as np
from jaxtyping import Float


@dataclasses.dataclass(frozen=True)
class PathPrior:
    """A path that wanders about a mean, once differentiable (Matérn-3/2).

    The state (f, df/dt) steps as z_n = A z_{n−1} + w_n, w ~ 𝒩(0, Q), from 𝒩(0, P_∞).

    Args:
        mean: μ, of the log of the expected count.
        variance: s², of the path about it.
        time_scale: ℓ, over which it forgets   [d].
        spacing: Δ, between two counts   [d].
    """

    mean: float
    variance: float
    time_scale: float
    spacing: float

    @property
    def transition(self) -> Float[np.ndarray, "2 2"]:
        """A = e^{−λΔ} [[1 + λΔ, Δ], [−λ²Δ, 1 − λΔ]], λ = √3 / ℓ."""
        rate, step = np.sqrt(3.0) / self.time_scale, self.spacing
        matrix = [[1.0 + rate * step, step], [-(rate**2) * step, 1.0 - rate * step]]
        return np.exp(-rate * step) * np.array(matrix)

    @property
    def stationary(self) -> Float[np.ndarray, "2 2"]:
        """P_∞ = s² diag(1, λ²)."""
        return self.variance * np.diag([1.0, 3.0 / self.time_scale**2])

    @property
    def kick(self) -> Float[np.ndarray, "2 2"]:
        """Q = P_∞ − A P_∞ Aᵀ."""
        carried = self.transition @ self.stationary @ self.transition.T
        return self.stationary - carried


@dataclasses.dataclass(frozen=True)
class PathDraws:
    """Draws of a path, and the work they took after the warm-up.

    Args:
        paths: The path about its mean, one row per draw.
        passes: How many times the sampler ran through the series, forward or back.
        steps: Its steps: leapfrog steps, or proposals.
    """

    paths: Float[np.ndarray, "draw time"]
    passes: float
    steps: float


def _innovations_model(counts: Any, prior: Any) -> None:
    import jax
    import jax.numpy as jnp
    import numpyro
    import numpyro.distributions as dist

    mean, transition, kick_factor, start_factor = prior
    # ε_n ~ 𝒩(0, I);  z₁ = L_∞ ε₁, z_n = A z_{n−1} + L_Q ε_n;  f_n = z_{n,1}
    normal = dist.Normal(0.0, 1.0).expand([counts.shape[0], 2]).to_event(2)
    kicks = numpyro.sample("kicks", normal)

    def advance(state: Any, kick: Any) -> tuple[Any, Any]:
        state = transition @ state + kick_factor @ kick
        return state, state[0]

    first = start_factor @ kicks[0]
    _, later = jax.lax.scan(advance, first, kicks[1:])
    path = numpyro.deterministic("path", jnp.concatenate([first[:1], later]))
    numpyro.sample("counts", dist.Poisson(jnp.exp(mean + path)), obs=counts)


@functools.lru_cache
def _sampler(draws: int, warmup: int, acceptance: float, tree_depth: int) -> Any:
    from numpyro.infer import MCMC, NUTS

    # kept, so that the records of a run reuse one compiled sampler
    return MCMC(
        NUTS(
            _innovations_model,
            target_accept_prob=acceptance,
            max_tree_depth=tree_depth,
        ),
        num_warmup=warmup,
        num_samples=draws,
        progress_bar=False,
        jit_model_args=True,
    )


def hamiltonian_path_sampler(
    counts: Float[np.ndarray, " time"],
    prior: PathPrior,
    *,
    draws: int,
    warmup: int,
    acceptance: float,
    tree_depth: int,
    seed: int,
) -> PathDraws:
    """Paths from p(f | y), by the no-U-turn sampler on the independent kicks.

    One leapfrog step is one gradient, a pass forward and a pass back.

    Args:
        counts: y, a count at every time.
        prior: The path before any count.
        draws: K.
        warmup: Draws thrown away while the sampler tunes itself.
        acceptance: The share of proposals the tuning aims to accept.
        tree_depth: A draw takes at most 2 to this power leapfrog steps.
        seed: The sampler's seed.

    Returns:
        The draws and their cost.
    """
    import jax
    import jax.numpy as jnp

    with jax.enable_x64(True):
        arrays = (
            prior.mean,
            jnp.asarray(prior.transition),
            jnp.linalg.cholesky(jnp.asarray(prior.kick)),
            jnp.linalg.cholesky(jnp.asarray(prior.stationary)),
        )
        sampler = _sampler(draws, warmup, acceptance, tree_depth)
        sampler.run(
            jax.random.key(seed),
            jnp.asarray(counts),
            arrays,
            extra_fields=("num_steps",),
        )
        steps = float(np.sum(sampler.get_extra_fields()["num_steps"]))
        paths = np.asarray(sampler.get_samples()["path"])
    return PathDraws(paths, passes=2.0 * steps, steps=steps)


@functools.lru_cache
def _auxiliary_chain(
    draws: int, warmup: int, acceptance: float, first_noise: float, adaptation: float
) -> Any:
    import jax
    import jax.numpy as jnp

    def normal(x: Any, mean: Any, noise: Any) -> Any:
        # log 𝒩(x; mean, h I), without the terms that cancel in the ratio
        return -jnp.sum((x - mean) ** 2) / (2.0 * noise)

    def forward(readings: Any, noise: Any, prior: Any) -> tuple[Any, Any]:
        # the filtered moments and log evidence of readings = f + 𝒩(0, h I)
        _, transition, kick, stationary = prior

        def advance(carry: Any, reading: Any) -> tuple[Any, Any]:
            mean, covariance, evidence = carry
            total = covariance[0, 0] + noise
            surprise = reading - mean[0]
            gain = covariance[:, 0] / total
            kept_mean = mean + gain * surprise
            kept = covariance - jnp.outer(gain, gain) * total
            evidence -= 0.5 * (jnp.log(2.0 * jnp.pi * total) + surprise**2 / total)
            ahead = transition @ kept @ transition.T + kick
            return (transition @ kept_mean, ahead, evidence), (kept_mean, kept)

        start = (jnp.zeros(2), stationary, 0.0)
        (_, _, evidence), moments = jax.lax.scan(advance, start, readings)
        return moments, evidence

    def backward(moments: Any, key: Any, prior: Any) -> Any:
        # z_N from its filtered law, then z_n given z_{n+1}
        _, transition, kick, _ = prior
        means, covariances = moments
        noise = jax.random.normal(key, means.shape)

        def root(covariance: Any) -> Any:
            # the square root of a 2 × 2 covariance that may be singular
            first = jnp.sqrt(jnp.maximum(covariance[0, 0], 0.0))
            cross = covariance[1, 0] / jnp.maximum(first, 1e-300)
            last = jnp.sqrt(jnp.maximum(covariance[1, 1] - cross**2, 0.0))
            return jnp.array([[first, 0.0], [cross, last]])

        def retreat(later: Any, inputs: Any) -> tuple[Any, Any]:
            mean, covariance, kick_noise = inputs
            ahead = transition @ covariance @ transition.T + kick
            gain = jnp.linalg.solve(ahead, transition @ covariance).T
            state = mean + gain @ (later - transition @ mean)
            state += root(covariance - gain @ ahead @ gain.T) @ kick_noise
            return state, state[0]

        last = means[-1] + root(covariances[-1]) @ noise[-1]
        inputs = (means[:-1], covariances[:-1], noise[:-1])
        _, earlier = jax.lax.scan(retreat, last, inputs, reverse=True)
        return jnp.concatenate([earlier, last[:1]])

    def chain(key: Any, counts: Any, prior: Any) -> Any:
        def likelihood(path: Any) -> Any:
            # Σ_n log p(y_n | f_n), Poisson with rate exp(μ + f)
            return jnp.sum(counts * (prior[0] + path) - jnp.exp(prior[0] + path))

        slope = jax.grad(likelihood)

        def step(carry: Any, inputs: Any) -> tuple[Any, Any]:
            path, log_noise = carry
            subkey, tuning = inputs
            near_key, path_key, accept_key = jax.random.split(subkey, 3)
            noise = jnp.exp(log_noise)
            # u = f + √h ξ and v(f) = u + h ∇ log p(y | f), with h = δ / 2
            near = path + jnp.sqrt(noise) * jax.random.normal(near_key, path.shape)
            ahead = near + noise * slope(path)
            moments, evidence = forward(ahead, noise, prior)
            proposal = backward(moments, path_key, prior)
            back = near + noise * slope(proposal)
            _, back_evidence = forward(back, noise, prior)
            # q(f′ | v) = p(f′) 𝒩(v; f′, h) / evidence(v), so the priors cancel
            gain = likelihood(proposal) + normal(near, proposal, noise)
            gain += normal(back, path, noise) - back_evidence
            gain -= likelihood(path) + normal(near, path, noise)
            gain -= normal(ahead, proposal, noise) - evidence
            accept = jnp.log(jax.random.uniform(accept_key)) < gain
            path = jnp.where(accept, proposal, path)
            log_noise += jnp.where(tuning, adaptation * (accept - acceptance), 0.0)
            return (path, log_noise), path

        total = warmup + draws
        inputs = (jax.random.split(key, total), jnp.arange(total) < warmup)
        start = (jnp.zeros(counts.shape), jnp.log(first_noise))
        _, paths = jax.lax.scan(step, start, inputs)
        return paths[warmup:]

    return jax.jit(chain)


def auxiliary_kalman_sampler(
    counts: Float[np.ndarray, " time"],
    prior: PathPrior,
    *,
    draws: int,
    warmup: int,
    acceptance: float,
    first_noise: float,
    adaptation: float,
    seed: int,
) -> PathDraws:
    """Paths from p(f | y), each smoothed from a noisy copy of the last and then
    accepted or refused.

    One proposal is two passes of a Kalman filter and one draw backward.

    Args:
        counts: y, a count at every time.
        prior: The path before any count.
        draws: K.
        warmup: Proposals thrown away while the step size is tuned.
        acceptance: The share of proposals the tuning aims to accept.
        first_noise: h, the noise of the stand-in readings the tuning starts from.
        adaptation: How far a proposal can move log h during the warm-up.
        seed: The sampler's seed.

    Returns:
        The draws and their cost.
    """
    import jax
    import jax.numpy as jnp

    with jax.enable_x64(True):
        matrices = (prior.transition, prior.kick, prior.stationary)
        arrays = (prior.mean, *(jnp.asarray(matrix) for matrix in matrices))
        chain = _auxiliary_chain(draws, warmup, acceptance, first_noise, adaptation)
        paths = np.asarray(chain(jax.random.key(seed), jnp.asarray(counts), arrays))
    return PathDraws(paths, passes=3.0 * draws, steps=float(draws))


def effective_draws(
    paths: Float[np.ndarray, "draw time"],
) -> Float[np.ndarray, " time"]:
    """How many independent draws the draws are worth, at each time."""
    from numpyro.diagnostics import effective_sample_size

    return np.asarray(effective_sample_size(paths[None]))

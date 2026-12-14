"""The cost cases of the strategies the knowledge base states with a library.

Each library is imported inside the function that calls it, so this module loads in
every environment; the strategies run in the ``libraries`` one, and ``REQUIRES``
names the module each needs, so a test can skip it elsewhere.
"""

from __future__ import annotations

import functools
import warnings
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np

from geobench.kb.backends.numpy.costs import (
    CostCase,
    Inputs,
    _pairs_are_all,
    _points_and_queries,
    _size,
)


# --- ball tree ---


def ball_tree_radius_query(
    points: np.ndarray, queries: np.ndarray, radius: float
) -> np.ndarray:
    """The points within r of each query, from a ball tree of the points.

    Examples:
        >>> points = np.array([[0.0, 0.0], [5.0, 5.0]])
        >>> found = ball_tree_radius_query(points, points[:1], 1.0)
        >>> [one.tolist() for one in found]
        [[0]]
    """
    from sklearn.neighbors import BallTree

    tree = BallTree(points)
    return tree.query_radius(queries, r=radius)


def _ball_pairs_are_all(inputs: Inputs, found: np.ndarray) -> bool:
    counts = [len(one) for one in found]
    queries = np.repeat(np.arange(len(found)), counts)
    points = np.concatenate([np.asarray(one, dtype=np.int64) for one in found])
    return _pairs_are_all(inputs, (queries, points))


# --- logistic regression ---


def logistic_regression(
    outcome: np.ndarray, predictors: np.ndarray, iterations: int
) -> np.ndarray:
    """p(y = 1) = σ(β₀ + ∑ⱼ βⱼ log xⱼ), fitted by I Newton steps of statsmodels.

    Examples:
        >>> rng = np.random.default_rng(0)
        >>> x = rng.random((2000, 1)) + 0.1
        >>> chance = 1 / (1 + np.exp(-2 * np.log(x[:, 0])))
        >>> y = (rng.random(2000) < chance).astype(float)
        >>> logistic_regression(y, x, 10).shape
        (2,)
    """
    import statsmodels.api as sm

    design = sm.add_constant(np.log(predictors))
    model = sm.Logit(outcome, design)
    with warnings.catch_warnings():
        # a tolerance below zero runs all I steps, and statsmodels then warns that it
        # stopped at its limit
        warnings.simplefilter("ignore")
        fitted = model.fit(method="newton", maxiter=iterations, tol=-1.0, disp=0)
    return np.asarray(fitted.params)


def _detection_curve(sizes: Mapping[str, float], rng: np.random.Generator) -> Inputs:
    count = _size(sizes, "n")
    columns = _size(sizes, "p")
    predictors = rng.random((count, columns - 1)) * 10.0 + 0.1
    weights = np.linspace(-1.0, 1.0, columns)
    # η = β₀ + ∑ⱼ βⱼ log xⱼ
    linear = weights[0] + np.log(predictors) @ weights[1:]
    chance = 1 / (1 + np.exp(-linear))
    outcome = (rng.random(count) < chance).astype(float)
    return {
        "outcome": outcome,
        "predictors": predictors,
        "iterations": _size(sizes, "I"),
        "weights": weights,
    }


def _logistic_recovers(inputs: Inputs, fitted: np.ndarray) -> bool:
    # within 0.3 of the β that made the outcomes: several standard errors (about 0.05
    # each) at the check's size
    return bool(np.allclose(fitted, inputs["weights"], atol=0.3))


# --- posterior sampling ---


def _regression_model(covariates: Any, observed: Any) -> None:
    import numpyro
    import numpyro.distributions as dist

    # β ~ 𝒩(0, 10² I)
    prior = dist.Normal(0.0, 10.0).expand([covariates.shape[1]])
    weights = numpyro.sample("weights", prior)
    # y ~ 𝒩(X β, 1)
    numpyro.sample("y", dist.Normal(covariates @ weights, 1.0), obs=observed)


@functools.lru_cache
def _sampler(draws: int, steps: int) -> Any:
    from numpyro.infer import HMC, MCMC

    # kept, so that a repeat at the same sizes times the sampling and not JAX's
    # compilation of it
    return MCMC(
        # a fixed L, with no trajectory length, so the step size can still adapt
        HMC(_regression_model, num_steps=steps, trajectory_length=None),
        num_warmup=draws // 4,
        num_samples=draws,
        progress_bar=False,
        jit_model_args=True,
    )


def posterior_sampling(
    covariates: np.ndarray, observed: np.ndarray, draws: int, steps: int, seed: int
) -> np.ndarray:
    """K draws of β from p(β | y), y ~ 𝒩(X β, 1), by HMC with L leapfrog steps each.

    Examples:
        >>> rng = np.random.default_rng(0)
        >>> X = rng.standard_normal((50, 2))
        >>> posterior_sampling(X, X @ np.array([1.0, -1.0]), 20, 5, 0).shape
        (20, 2)
    """
    import jax

    sampler = _sampler(draws, steps)
    sampler.run(jax.random.PRNGKey(seed), covariates, observed)
    return np.asarray(sampler.get_samples()["weights"])


def _regression_data(sizes: Mapping[str, float], rng: np.random.Generator) -> Inputs:
    rows = _size(sizes, "n")
    columns = _size(sizes, "p")
    covariates = rng.standard_normal((rows, columns))
    weights = np.linspace(-1.0, 1.0, columns)
    observed = covariates @ weights + rng.standard_normal(rows)
    return {
        "covariates": covariates,
        "observed": observed,
        "draws": _size(sizes, "K"),
        "steps": _size(sizes, "L"),
        # the sampler's key comes from the batch's generator, as the data do
        "seed": int(rng.integers(2**31)),
        "weights": weights,
    }


def _posterior_centres(inputs: Inputs, draws: np.ndarray) -> bool:
    # the posterior mean is within 0.3 of the β that made the data: several posterior
    # standard deviations (about 1/√n) at the check's size
    shape = (inputs["draws"], inputs["weights"].size)
    centre = draws.mean(axis=0)
    return draws.shape == shape and bool(
        np.allclose(centre, inputs["weights"], atol=0.3)
    )


# --- stochastic gradient descent ---


@functools.lru_cache
def _adam(batch: int) -> Callable[..., Any]:
    import jax
    import jax.numpy as jnp
    import optax

    optimiser = optax.adam(1.0e-2)

    def loss(params: Any, features: Any, targets: Any) -> Any:
        # ℒ(β) = ‖X_b β − y_b‖² / (2B)
        residual = features @ params - targets
        return residual @ residual / (2 * batch)

    def descend(covariates: Any, observed: Any, starts: Any) -> Any:
        def step(carry: tuple, start: Any) -> tuple:
            params, opt_state = carry
            features = jax.lax.dynamic_slice_in_dim(covariates, start, batch)
            targets = jax.lax.dynamic_slice_in_dim(observed, start, batch)
            grads = jax.grad(loss)(params, features, targets)
            updates, opt_state = optimiser.update(grads, opt_state)
            params = optax.apply_updates(params, updates)
            return (params, opt_state), None

        params = jnp.zeros(covariates.shape[1])
        opt_state = optimiser.init(params)
        (params, _), _ = jax.lax.scan(step, (params, opt_state), starts)
        return params

    # kept, so that a repeat times the K steps and not their compilation
    return jax.jit(descend)


def stochastic_gradient_descent(
    covariates: np.ndarray, observed: np.ndarray, steps: int, batch: int, seed: int
) -> np.ndarray:
    """K steps of Adam on ℒ(β) = ‖X_b β − y_b‖² / (2B), each on a batch of B rows.

    Examples:
        >>> rng = np.random.default_rng(0)
        >>> X = rng.standard_normal((256, 3))
        >>> stochastic_gradient_descent(X, X @ np.ones(3), 10, 32, 0).shape
        (3,)
    """
    rows = covariates.shape[0]
    starts = np.random.default_rng(seed).integers(0, rows - batch + 1, steps)
    params = _adam(batch)(covariates, observed, starts)
    return np.asarray(params)


def _batched_regression(sizes: Mapping[str, float], rng: np.random.Generator) -> Inputs:
    columns = _size(sizes, "p")
    batch = _size(sizes, "B")
    covariates = rng.standard_normal((max(4 * batch, 1000), columns))
    weights = np.linspace(-1.0, 1.0, columns)
    return {
        "covariates": covariates,
        "observed": covariates @ weights,
        "steps": _size(sizes, "K"),
        "batch": batch,
        # the minibatches are drawn from the batch's generator, as the data are
        "seed": int(rng.integers(2**31)),
        "weights": weights,
    }


def _descended(inputs: Inputs, params: np.ndarray) -> bool:
    # noise-free data: K steps of Adam at a rate of 0.01 end within a few steps of the
    # weights that made it
    return bool(np.allclose(params, inputs["weights"], atol=0.05))


# --- distributed mean ---


def distributed_mean(values: np.ndarray, block: int) -> float:
    """x̄ = (1/n) ∑ xᵢ, summed block by block by Dask.

    Examples:
        >>> distributed_mean(np.arange(10.0), 3)
        4.5
    """
    import dask.array as da

    blocks = da.from_array(values, chunks=block)
    total = blocks.sum().compute()
    return float(total / values.size)


def _blocked_values(sizes: Mapping[str, float], rng: np.random.Generator) -> Inputs:
    return {"values": rng.random(_size(sizes, "n")), "block": _size(sizes, "B")}


def _blocked_mean_is(inputs: Inputs, mean: float) -> bool:
    return bool(np.isclose(mean, inputs["values"].mean()))


LIBRARY_CASES: dict[str, CostCase] = {
    "ball_tree_radius_query": CostCase(
        ball_tree_radius_query, _points_and_queries, _ball_pairs_are_all
    ),
    "logistic_regression": CostCase(
        logistic_regression, _detection_curve, _logistic_recovers, drop=("weights",)
    ),
    "posterior_sampling": CostCase(
        posterior_sampling, _regression_data, _posterior_centres, drop=("weights",)
    ),
    "stochastic_gradient_descent": CostCase(
        stochastic_gradient_descent,
        _batched_regression,
        _descended,
        drop=("weights",),
    ),
    "distributed_mean": CostCase(distributed_mean, _blocked_values, _blocked_mean_is),
}

# The module each strategy of LIBRARY_CASES imports: a test skips it where missing.
REQUIRES: dict[str, str] = {
    "ball_tree_radius_query": "sklearn",
    "logistic_regression": "statsmodels",
    "posterior_sampling": "numpyro",
    "stochastic_gradient_descent": "optax",
    "distributed_mean": "dask",
}

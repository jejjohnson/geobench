"""Checks of the readings, the layers and the scores, against dense formulas.

PYTHONPATH=../../src uv run --locked python check.py
"""

import jax
import jax.numpy as jnp
import kernellib as kl
import numpy as np
import pyrox_gp as px
from model import CONFIG, readings, scores


# fewer readings are among the more ones, and no hidden cell is read
few, many = readings(20230315, 50), readings(20230315, 400)
assert np.array_equal(few[0], many[0][:50]) and np.array_equal(few[2], many[2])
assert not {tuple(p) for p in many[0]} & {tuple(p) for p in many[2]}
print("no hidden cell is read")

# a layer with an inducing point at every reading and the best weights is the exact GP, and its bound is the evidence
x, ice, at, _ = few
x, at, y = (
    jnp.asarray(x),
    jnp.asarray(at[:200]),
    jnp.asarray((ice - ice.mean()) / ice.std()),
)
kernel, noise = kl.Matern(0.4, 0.8, nu=CONFIG["nu"]), 0.02
prior = px.SparseGPPrior(kernel, Z=x, jitter=1e-9)
U = jnp.linalg.solve(
    jnp.linalg.cholesky(kernel(x, x) + 1e-9 * jnp.eye(len(x))), kernel(x, x)
).T
S = jnp.linalg.inv(jnp.eye(len(x)) + U.T @ U / noise)
guide = px.WhitenedGuide((S @ U.T @ y / noise)[None], jnp.linalg.cholesky(S)[None])
deep, exact = px.DeepGP([px.InducingLayer(prior, guide, None)]), px.GPPrior(kernel, x)
mean, var = (a[0, :, 0] for a in deep.propagate(at, jnp.zeros((1, 1, 0))))
theirs = exact.condition(y, noise).predict(at)
assert abs(mean - theirs[0]).max() < 1e-4 and abs(var - theirs[1]).max() < 1e-4
bound = px.deep_gp_elbo(deep, px.GaussianLikelihood(noise), x, y, jax.random.key(0))
assert abs(bound - exact.log_marginal(y, noise)) < 1e-3
print("a layer with a point at every reading is the exact GP")

# random waves: over many draws, their products are the kernel
draws = [
    px.RandomFeatureLayer.init(
        jax.random.key(i), kernel, 2, 1, num_features=100
    ).features(x[:10])
    for i in range(100)
]
assert abs(np.mean([p @ p.T for p in draws], 0) - kernel(x[:10], x[:10])).max() < 0.03
print("random waves average to the kernel")

# the scores of a normal are what they should be
rng = np.random.default_rng(0)
z = rng.normal(size=100000)
said = scores((np.zeros((1, 100000)), np.ones((1, 100000)), np.zeros(1)), z, 2.0)
assert (
    abs(said["inside"] - 0.9) < 0.005
    and abs(said["nats"] + 0.5 * np.log(2 * np.pi * np.e * 4)) < 0.01
    and abs(said["error"] - 2 * np.sqrt(2 / np.pi)) < 0.01
)
print("the scores of a normal are right")

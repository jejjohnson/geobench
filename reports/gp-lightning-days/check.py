"""The formulas of `model.py` against brute force: dense algebra, integrals on a grid, and a problem whose answer is known.

PYTHONPATH=../../src uv run --locked python check.py
"""

import gaussx_infer as gi
import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
from exact import particles
from exact import seen as all_seen
from exact import times as all_times
from exact import y as all_y
from hide import beta, logistic, under_a_gaussian
from maps import dense
from model import (
    LAPLACE,
    averaged,
    chain,
    counts,
    covariance,
    draws,
    ep,
    fit,
    on_the_map,
    season,
)
from pyrox_lgm import LGMPrior


close = lambda a, b, tol=1e-8: np.testing.assert_allclose(
    np.asarray(a), np.asarray(b), atol=tol, rtol=0
)
key = jax.random.key(0)
theta = jnp.array([0.4, 0.6])

# the chain with its season is the dense prior: the filter's evidence for Gaussian noise
t = jnp.arange(300.0)
y = jax.random.normal(key, (300,))
K = covariance(theta, t) + 0.5 * jnp.eye(300)
dense_value = -0.5 * (
    y @ jnp.linalg.solve(K, y) + jnp.linalg.slogdet(K)[1] + 300 * jnp.log(2 * jnp.pi)
)
close(chain(theta, t).condition(y, jnp.asarray(0.5)).log_marginal, dense_value, 1e-5)
print("chain = dense prior")

# one yes at one time: EP's evidence is the integral, and its two moments are the true ones
one, yes = jnp.array([0.0]), jnp.array([1.0])
size, middle = jnp.exp(theta[0]), jnp.array([-0.7, 0, 0, 0, 0])
f = jnp.linspace(-25, 25, 200001)
post = (
    jnp.exp(-0.5 * ((f + 0.7) / size) ** 2)
    / size
    / jnp.sqrt(2 * jnp.pi)
    * jax.nn.sigmoid(f)
)
Z = jnp.trapezoid(post, f)
r = fit(theta, one, yes, jnp.array([True]), ep(order=60), middle)
close(r.log_marginal_approx, jnp.log(Z), 1e-6)
close(r.q_mean[0], jnp.trapezoid(post * f, f) / Z, 1e-5)
close(
    averaged(r.q_mean, r.q_var, 80)[0],
    jnp.trapezoid(jnp.exp(-0.5 * (f - r.q_mean) ** 2 / r.q_var) * jax.nn.sigmoid(f), f)
    / jnp.sqrt(2 * jnp.pi * r.q_var[0]),
    1e-6,
)
print("EP on one day = the integral")

# a hole changes nothing: with and without the day
few = jnp.arange(12.0)
b = jnp.asarray(np.random.default_rng(1).integers(0, 2, 12), float)
hole = jnp.ones(12, bool).at[5].set(False)
keep = np.flatnonzero(np.asarray(hole))
for how in (ep(), LAPLACE):
    close(
        fit(theta, few, b, hole, how, middle).q_mean[keep],
        fit(theta, few[keep], b[keep], hole[keep], how, middle).q_mean,
        1e-5,
    )
print("a hole is a site with precision zero")

# exact draws against the integral over two correlated days
two, C = b[:2], covariance(theta, few[:2]) - 100.0 * season(few[:2]) @ season(few[:2]).T
g = jnp.linspace(-14, 14, 1401)
G = jnp.stack(jnp.meshgrid(g, g, indexing="ij"), -1).reshape(-1, 2)
w = jnp.exp(-0.5 * jnp.einsum("ni,ij,nj->n", G, jnp.linalg.inv(C), G)) * jax.nn.sigmoid(
    (2 * two - 1) * G
).prod(1)
true = (w[:, None] * G).sum(0) / w.sum()
got = draws(
    key,
    jnp.zeros(2),
    C,
    jnp.zeros(2),
    jnp.full(2, 0.2),
    lambda f: jax.nn.log_sigmoid((2 * two - 1) * f).sum(),
    None,
    keep=40000,
)
close(got.mean(0), true, 0.03)
print(
    "the slice sampler = the integral",
    np.asarray(got.mean(0)).round(3),
    np.asarray(true).round(3),
)

# the particle filter: with a mean far above every weather, all days are a yes and the evidence is known
zero = particles(key, jnp.array([-6.0, 0.0]), jnp.zeros(len(all_times)))
close(zero, -np.log(2) * int(all_seen.sum()), 1.0)
assert len(all_y) == len(all_times)
print("the particle filter without weather = coin tosses")

# the map: K = A Q^-1 A', and the library's Laplace evidence against dense algebra
km = np.stack(np.meshgrid(np.arange(5) * 30.0, np.arange(5) * 30.0), -1).reshape(-1, 2)
k = np.random.default_rng(2).integers(0, 9, 25).astype(float)
model, table = on_the_map(km), counts(km, k, 10)
K = dense(model, table, jnp.array([200.0, 1.3]))
r = LGMPrior(model.components).condition_nongauss(
    {"field.range_sigma": jnp.array([200.0, 1.3])}, model.likelihood, table
)
f, v = r.predict(table)
f = f - table["offset"][0]
p = jax.nn.sigmoid(f + table["offset"][0])
lam = 10 * p * (1 - p)
seat = gi.site_posterior(
    jnp.zeros(25),
    lx.MatrixLinearOperator(K, lx.positive_semidefinite_tag),
    k - 10 * p + lam * f,
    lam,
)
close(seat.mean, f, 1e-7)
close(seat.variance(), v, 1e-8)
print("sparse = dense on a small map")

# the scores: tables that sum to one, and a logistic regression at its summit
close(
    under_a_gaussian(29, np.array([-3.0, 0.5]), np.array([0.5, 2.0])).sum(1), 1, 1e-10
)
close(beta(np.array([0.01, 0.6]), 7.0, 31).sum(1), 1, 1e-10)
X = np.asarray(season(t))
target = (np.random.default_rng(3).random(300) < 0.3).astype(float)
w = logistic(X, target)
close(X.T @ (target - 1 / (1 + np.exp(-X @ w))) - 1e-3 * w, 0, 1e-6)
print("all good")

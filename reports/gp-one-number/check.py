"""Checks of `model.py`: the averages against random numbers, and the bound against the GP that it has to be when nothing is hidden.

PYTHONPATH=../../src uv run --project ../gp-ships-and-drifters --locked python check.py
"""

import jax.numpy as jnp
import numpy as np
from model import Bayes, Linear, averages, far, kernel


rng = np.random.default_rng(0)
Q, M = 2, 6
length, size = np.array([0.8, 1.7]), 1.3
Z, mu, v = rng.normal(size=(M, Q)), rng.normal(size=(1, Q)), np.array([[0.3, 0.05]])

one, two = averages(mu, v, Z, length, size)
k = np.asarray(
    kernel(mu + np.sqrt(v) * rng.standard_normal((400_000, Q)), Z, length, size)
)
print(
    "Ψ₁ and Ψ₂ against 400,000 draws:",
    abs(k.mean(0) - one[0]).max(),
    abs(k.T @ k / len(k) - two[0]).max(),
)
assert (
    abs(k.mean(0) - one[0]).max() < 4e-3 and abs(k.T @ k / len(k) - two[0]).max() < 4e-3
)

# with known places, and an inducing place at each, the bound is the evidence of an ordinary GP
celsius = np.cumsum(rng.normal(size=(12, 4)), 0)
way = Bayes(celsius, 2, 1)
x, noise = 1.5 * rng.normal(size=(12, 2)), np.array([0.1, 0.2, 0.3, 0.4])
p = dict(
    length=np.log(length),
    size=np.log(size),
    noise=np.log(noise),
    mu=x,
    v=np.full((12, 2), np.log(1e-9)),
    Z=x,
)
exact = 0.0
for y, s in zip(way.y.T, noise, strict=True):
    C = np.asarray(kernel(x, x, length, size)) + s * np.eye(12)
    exact += -0.5 * (y @ np.linalg.solve(C, y) + np.linalg.slogdet(2 * np.pi * C)[1])
bound = float(way.evidence(p) + far(x, jnp.exp(p["v"])).sum())
print("bound", bound, "evidence", exact)
assert 0 <= exact - bound < 1e-2

# PCA with every component keeps the covariance, so the filling in is ordinary regression
line, seen = Linear(celsius, 3), np.array([True, True, True, False])
assert np.linalg.matrix_rank(line.C) == 4
mean, _ = line.fill(celsius, seen)
assert np.allclose(
    mean[:, :3],
    celsius[:, :3],
    atol=3 * np.sqrt(np.linalg.eigvalsh(line.C)[0]) * line.scale.max(),
)
print("all good")

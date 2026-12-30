"""Checks of the cases, the objectives and the scores, against dense formulas and many draws.

PYTHONPATH=../../src uv run --project ../gp-ice-edge --locked python check.py
"""

import jax
import jax.numpy as jnp
import numpy as np
import pyrox_gp as px
from model import (
    CONFIG,
    HERE,
    cases,
    first_numbers,
    halves,
    mean_of_logs,
    scores,
    stack,
)
from scipy.special import ndtr

from geobench.tutorials.settings import read_settings


SWEEP = read_settings(HERE / "sweep.py")

# a case is the last hour, and the reading an hour later
x, y, day = cases("CO_Boulder_14_W")
with np.load(HERE / "data/sun.npz") as file:
    clear, first = (
        file["CO_Boulder_14_W"] / 1000,
        float(file["CO_Boulder_14_W_first"]) / 1440
        + float(file["CO_Boulder_14_W_place"][1]) / 360,
    )
now = np.round((day - first) * 288).astype(int)
assert np.allclose(clear[now], x[:, 0]) and np.allclose(clear[now + 12], y)
assert np.allclose(np.mean([clear[now - k] for k in range(12)], 0), x[:, 1])
for station in SWEEP["station"]:  # the weeks change at night
    day = cases(station, every=1)[2]
    assert np.all((day - 1 / 24) // 7 == (day + 1 / 24) // 7)
print("a case is an hour, and what comes an hour later, in the same week")

# fixed points give the same bound as many random draws
a, b, *_ = halves("CO_Boulder_14_W")
a, b = jnp.asarray(a[:50]), jnp.asarray(b[:50])
p, omegas = first_numbers(a, 2, False, None, 0)
p["layers"][0]["scale"] = 0.8 * p["layers"][0]["scale"] / CONFIG["inner_scale"]
p["layers"][1]["mean"] = jax.random.normal(
    jax.random.key(3), p["layers"][1]["mean"].shape
)
deep, likelihood = stack(p["layers"], omegas), px.GaussianLikelihood(0.2)
nodes, share = np.polynomial.hermite_e.hermegauss(20)
ours = mean_of_logs(
    deep,
    likelihood,
    a,
    b,
    jnp.asarray(nodes)[:, None],
    jnp.log(share / share.sum()),
    50,
)
theirs = px.deep_gp_elbo(deep, likelihood, a, b, jax.random.key(0), num_samples=4000)
assert abs(ours - theirs) < 0.01 * abs(theirs)
print("fixed points and many draws give the same bound")

# the average of the logs is never above the log of the average (Jensen)
draws = jax.random.normal(jax.random.key(1), (4000, 50, 1))
assert (
    theirs < deep.log_predictive(a, b, draws, likelihood).sum() - deep.kl_divergence()
)
print("the bound is below the log of the average")

# the scores of a normal: log density, CRPS (Gneiting and Raftery 2007), and flat ranks
z = np.random.default_rng(0).normal(size=20000)
said = scores((np.zeros((1, 20000)), np.ones((1, 20000)), np.zeros(1)), z, 0.5)
exact = (
    z * (2 * ndtr(z) - 1)
    + 2 * np.exp(-0.5 * z**2) / np.sqrt(2 * np.pi)
    - 1 / np.sqrt(np.pi)
).mean() * 0.5
assert (
    abs(said["crps"] - exact) < 0.01 * exact
    and abs(said["nats"] + 0.5 * np.log(2 * np.pi * 0.25) + 0.5 * (z**2).mean()) < 1e-6
)
assert (
    max(abs(np.array(said["ranks"]) - 0.05)) < 0.006 and abs(said["most"] - 0.9) < 0.01
)
print("the scores of a normal are right")

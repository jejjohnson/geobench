"""Checks of `model.py`: the bound against the exact evidence, and against sampling.

PYTHONPATH=../../src uv run --project ../gp-ships-and-drifters --locked python check.py
"""

import jax
import jax.numpy as jnp
import numpy as np
from model import One, Two, kernel
from scipy.special import logsumexp


rng = np.random.default_rng(0)
day = np.sort(rng.uniform(0, 365, 8))
celsius = 5 * np.cos(day / 58) + rng.normal(size=8) * np.exp(np.sin(day / 58))
way = Two(day, celsius)

# no GP for g left: the bound is the evidence of a GP with one noise
flat = way.p | dict(size_g=np.log(1e-6), lam=np.full(8, np.log(0.5)))
plain = float(One(day, celsius).evidence(flat, np.exp(flat["noise"]) * np.ones(8)))
print("no second GP: bound", float(way.elbo(flat)), "evidence", plain)
assert abs(float(way.elbo(flat)) - plain) < 1e-5  # the jitter of the kernel of g

# with it, the bound lies below the evidence, which we get by averaging over 40,000 draws of g
p = way.p | dict(size_g=np.log(0.8))
K = np.exp(2 * p["size_g"]) * np.asarray(
    kernel(day, day, np.exp(p["length_g"]))
) + 1e-6 * np.eye(8)
g = p["noise"] + rng.standard_normal((40_000, 8)) @ np.linalg.cholesky(K).T
each = np.asarray(jax.vmap(lambda g: way.evidence(p, jnp.exp(g)))(g))
exact, error = (
    logsumexp(each) - np.log(len(g)),
    np.std(np.exp(each - each.max()))
    / np.mean(np.exp(each - each.max()))
    / np.sqrt(len(g)),
)
bound = float(way.elbo(p))
print("two GPs: bound", bound, "evidence", exact, "+-", error)
assert bound < exact + 3 * error and exact - bound < 1.0

# the mean of e^g in the spread of a reading, and the averaged score, against draws from both posteriors
at = np.array([40.0, 200.0])
f, vf, g, vg = way.at(at)
draws = (
    f
    + np.sqrt(vf) * rng.standard_normal((400_000, 2))
    + np.exp((g + np.sqrt(vg) * rng.standard_normal((400_000, 2))) / 2)
    * rng.standard_normal((400_000, 2))
)
print("spread", way.spread(at), "draws", draws.std(0))
assert np.allclose(way.spread(at), draws.std(0), rtol=0.02)
print("all good")

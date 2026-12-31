"""Checks of the numbers of tutorial 6.1 against other ways to them. Run by hand."""

import json
import time

import jax
import jax.numpy as jnp
import numpy as np
from laws import best
from pyrox_xtreme.primitives import gev_icdf
from scipy.stats import genextreme
from shared import HERE, climb, climb_all, loss


fit = json.loads((HERE / "fits/likelihood.json").read_text())
y = np.array(fit["maxima"])

# the top, against chapter 4's Nelder-Mead and SciPy's own fit
assert np.allclose(fit["best"], best(y)["best"], atol=1e-4)
c, place, width = genextreme.fit(y, 0.2, loc=41.8, scale=1.6)
print("SciPy", place, width, -c)
assert np.allclose(fit["best"], [place, width, -c], atol=2e-3)

# the curvature, against small steps of the gradient
v, spread, _ = climb(jnp.asarray(y))
slope = jax.grad(loss)
small = 1e-5 * np.eye(3)
bend = np.array([(slope(v + e, y) - slope(v - e, y)) / 2e-5 for e in small])
assert np.allclose(np.linalg.inv(bend), spread, rtol=1e-4)

# at the top the pulls cancel, and leaving a year out is close to one linear step
votes = fit["votes"]
assert abs(sum(votes["pull"])) < 1e-3
off = np.abs(np.subtract(votes["guess"], votes["shape"]))
print(
    "one step against a new fit: at most",
    off.max(),
    "and without 1995",
    np.sort(off)[-2],
)
assert np.sort(off)[-2] < 0.015

# many made-up records: the batch agrees with one search at a time
u = jnp.asarray(np.random.default_rng(3).uniform(size=(10000, 72)))
many = gev_icdf(u, *fit["best"])
climb_all(many)[0].block_until_ready()
start = time.time()
got = np.asarray(climb_all(many)[0])
print(f"{len(many)} records in {time.time() - start:.1f} s")
for i in range(5):
    one = best(np.asarray(many[i]))["best"]
    assert np.allclose([got[i, 0], np.exp(got[i, 1]), got[i, 2]], one, atol=1e-3)
print("all good")

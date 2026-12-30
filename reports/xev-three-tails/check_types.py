"""Checks of the numbers of tutorial 4.1 against other ways to them. Run by hand."""

import json

import jax.numpy as jnp
import numpy as np
from fit_types import PARENTS, distance, longer
from laws import HERE, NAMES, SEVILLE, seville
from pyrox_xtreme.primitives import gev_cdf, gev_icdf
from scipy.stats import genextreme


fit = json.loads((HERE / "fits/types.json").read_text())
rng, y = np.random.default_rng(1), seville().to_numpy()

# the maximum of k values of a law has the law that `longer` says
for shape in (-0.22, 0.0, 0.18):
    law = (41.7, 1.7, shape)
    v = np.linspace(39, 48, 50)
    for k in (2, 7):
        one = np.asarray(gev_cdf(v, *law)) ** k
        assert np.allclose(one, np.asarray(gev_cdf(v, *map(float, longer(k, *law)))))
print("a power of the GEV is a GEV")

# the distances, against simulated maxima
for name, (parent, shape) in PARENTS.items():
    n = 100
    b = parent.ppf(np.exp(-1 / n))
    a = parent.cdf(b) / (n * parent.pdf(b))
    z = np.sort((parent.ppf(rng.uniform(size=200000) ** (1 / n)) - b) / a)
    gap = np.abs(np.asarray(gev_cdf(z, 0.0, 1.0, shape)) - (np.arange(z.size) + 0.5) / z.size)
    print(name, "simulated", round(float(gap.max()), 4), "exact", round(distance(parent, shape, n), 4))
    assert abs(gap.max() - distance(parent, shape, n)) < 0.005

# the best law against SciPy, whose c is −ξ
c, place, width = genextreme.fit(y, 0.2, loc=y.mean(), scale=y.std())
assert np.allclose([place, width, -c], fit["mle"]["best"], atol=2e-3)

# the posterior against the chains of tutorial 1.1
chains = json.loads((SEVILLE / "fits/fit.json").read_text())["all"]
for name in (*NAMES, "level"):
    print(name, "chains", np.round(chains[name], 2), "grid", np.round(fit["all"][name], 2))
    assert np.allclose(chains[name], fit["all"][name], atol=0.12)

# 1 − 1/e of the years pass the location, whatever the shape
for shape in (-0.3, 0.0, 0.3):
    made = np.asarray(gev_icdf(jnp.asarray(rng.uniform(size=100000)), 1.0, 2.0, shape))
    assert abs((made > 1).mean() - (1 - np.exp(-1))) < 0.006
print("all good")

"""Checks of the numbers of tutorial 4.3 against other ways to them. Run by hand."""

import json

import jax.numpy as jnp
import numpy as np
from fit_frechet import CONFIG, RAIN
from laws import CONFIG as SHARED
from laws import HERE, NAMES
from pyrox_xtreme.primitives import gev_icdf
from scipy.special import gamma
from scipy.stats import genextreme


fit = json.loads((HERE / "fits/frechet.json").read_text())
rng = np.random.default_rng(1)

# the posterior against the chains of tutorial 1.2, and the best law against SciPy
chains = json.loads((RAIN.parent / "fits/fit.json").read_text())["gev"]
ours = fit["opinions"]["gev"]
for name, off in zip(NAMES, (0.8, 0.8, 0.02), strict=True):
    print(name, "chains", np.round(chains[name], 2), "grid", np.round(ours[name], 2))
    assert np.allclose(chains[name], ours[name], atol=off)
c, place, width = genextreme.fit(fit["maxima"], -0.2, loc=55, scale=28)
assert np.allclose([place, width, -c], fit["mle"]["best"], atol=2e-2)

# the shares of the averages, against forty million made-up years
law = [ours[n][0] for n in NAMES]
many = [np.asarray(gev_icdf(jnp.asarray(rng.uniform(size=4_000_000)), *law)) for _ in range(10)]
level = float(gev_icdf(1 - 1 / 88, *law))
for k in (1, 2, 3):
    up, all_ = (sum((np.where(y > at, y, 0) ** k).sum() for y in many) for at in (level, 0))
    exact = fit["shares"][str(k)][CONFIG["shares"].index(88)]
    print(f"power {k}: made up {up / all_:.3f}, exact {exact:.3f}")
    assert abs(up / all_ - exact) < 0.02 * k

# the average of a power of the distance to the floor, for the page's formula
shape, k = 0.18, 2
y = np.asarray(gev_icdf(jnp.asarray(rng.uniform(size=4_000_000)), 0.0, 1.0, shape)) + 1 / shape
assert abs((y**k).mean() / (shape**-k * gamma(1 - k * shape)) - 1) < 0.005
assert SHARED["period"] == 100
print("all good")

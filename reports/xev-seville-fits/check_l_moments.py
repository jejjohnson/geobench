"""Checks of tutorial 6.4: the L-moments against SciPy's, the diagram's line against the formulas of Hosking, and a law that comes back from its own quantiles."""

import json

import jax.numpy as jnp
import numpy as np
from fit_l_moments import by_l_moments, ratios_of
from laws import seville
from pyrox_xtreme.primitives import gev_icdf
from scipy.stats import lmoment
from shared import HERE


fit = json.loads((HERE / "fits/l_moments.json").read_text())
theirs = lmoment(seville().to_numpy(), order=[1, 2, 3, 4])
print("Seville", np.round(fit["moments"], 4), "SciPy", np.round(theirs, 4))
assert np.allclose(fit["moments"], theirs, atol=1e-8)

xi = np.array([-0.4, -0.2, 0.1, 0.4])
p2, p3, p4 = (b**xi - 1 for b in (2, 3, 4))
t3, t4 = 2 * p3 / p2 - 3, (5 * p4 - 10 * p3 + 6 * p2) / p2
ours = ratios_of(xi)
print("ratios", np.round(ours, 4), "formulas", np.round([t3, t4], 4))
assert np.allclose(ours, [t3, t4], atol=1e-3)

even = (np.arange(20_000) + 0.5) / 20_000
back = by_l_moments(np.asarray(gev_icdf(jnp.asarray(even), 41.8, 1.7, -0.22))[None])[0]
print("a law from its own quantiles", back.round(4))
assert np.allclose(back, [41.8, 1.7, -0.22], atol=2e-3)

for name in ("heat", "rain"):
    row = fit["judge"][name]["rows"][1]
    assert row["years"] == 15
    assert row["l_moments"]["typical"] < row["likelihood"]["typical"]
print("all good")

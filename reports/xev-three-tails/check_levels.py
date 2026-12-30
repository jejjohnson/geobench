"""Checks of the numbers of tutorial 4.5 against other ways to them. Run by hand."""

import json

import numpy as np
from fit_levels import DROP, bent, likely, slope
from laws import CONFIG, HERE, SEVILLE, best, level


T = CONFIG["period"]
fit = json.loads((HERE / "fits/levels.json").read_text())
y = np.array(fit["maxima"])
top = likely(y)

# the best law of tutorial 4.1, and the posterior of 1.1's chains
assert np.allclose(top, best(y)["best"], atol=2e-3)
chains = json.loads((SEVILLE / "fits/fit.json").read_text())["all"]["level"]
print("level: chains", np.round(chains, 2), "grid", np.round(fit["ways"]["posterior"][str(T)], 2))
assert np.allclose(chains, fit["ways"]["posterior"][str(T)], atol=0.12)

# the gradient of the level against small steps
g, small = np.asarray(slope(top, float(T))), 1e-5
steps = [(level(T, *(top + small * e)) - level(T, *(top - small * e))) / (2 * small) for e in np.eye(3)]
assert np.allclose(g, steps, rtol=1e-5)
assert (np.linalg.eigvalsh(np.asarray(bent(top, y))) > 0).all()

# the profile, from a scan over the level and from the likelihood region
for t, p in fit["pictures"].items():
    region = fit["ways"]["profile"][t][1:]
    print(t, "years: scan", np.round(p["crossing"], 2), "region", np.round(region, 2))
    assert np.allclose(p["crossing"], region, atol=0.06)
assert abs(DROP - 1.353) < 1e-3
print("all good")

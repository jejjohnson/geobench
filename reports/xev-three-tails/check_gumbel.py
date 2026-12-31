"""Checks of the numbers of tutorial 4.2 against other ways to them. Run by hand."""

import json

import numpy as np
from fit_gumbel import by_hand
from laws import CONFIG, HERE
from scipy.stats import gumbel_r, norm


T = CONFIG["period"]
fit = json.loads((HERE / "fits/gumbel.json").read_text())
types = json.loads((HERE / "fits/types.json").read_text())
rng = np.random.default_rng(1)

# the most likely line against SciPy, and the full posterior against tutorial 4.1
line = fit["mle"]["gumbel"][:2]
assert np.allclose(gumbel_r.fit(fit["maxima"]), line, atol=2e-3)
assert np.allclose(fit["gev"]["levels"][str(T)], types["all"]["level"], atol=1e-6)
assert np.allclose(fit["growing"]["gev"][-1], types["all"]["level"], atol=1e-6)


# two ways to a line: how far apart are they when the maxima do come from a Gumbel?
def far(y):
    return gumbel_r.isf(1 / T, *gumbel_r.fit(y)) - gumbel_r.isf(1 / T, *by_hand(y)["moments"])


apart = far(np.array(fit["maxima"]))
off = [far(gumbel_r.rvs(*line, size=len(fit["maxima"]), random_state=rng)) for _ in range(1000)]
print(f"likelihood and moments are {apart:.2f} °C apart, and as far in {np.mean(np.abs(off) > apart):.1%} of made-up records")

# the exact levels of the largest of n normal values, against simulated ones
for r in fit["normals"][:4]:
    y = norm.isf(-np.expm1(np.log(rng.uniform(size=400000)) / r["n"]))
    place, unit = gumbel_r.fit(y[:100000])
    made, exact = (np.quantile(y, 1 - 1 / T) - place) / unit, r["levels"][str(T)]["exact"]
    print(r["n"], "simulated", round(made, 2), "exact", round(exact, 2))
    assert abs(made - exact) < 0.08
print("all good")

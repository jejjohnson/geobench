"""Checks of the numbers of tutorial 5.2 against other ways to them. Run by hand."""

import json

import jax
import numpy as np
from choice import DAYS, LINES, best_many, misfit
from fit_rules import CONFIG as RULES, size, truth
from peaks import CONFIG as SHARED, ENDS, HERE, YEARS, padded, posterior, rain, storms
from pyrox_xtreme.primitives import gpd_return_level
from scipy import stats

from geobench.tutorials.peaks import peak_level


fit = json.loads((HERE / "fits/choice.json").read_text())
days = rain()
assert days.size == DAYS

# the search over ξ/σ, and the misfit, against SciPy
for u in (5, 26.489, 60):
    e = storms(days, u)[0] - u
    scale, shape = map(float, best_many(*padded(e)))
    c, _, s = stats.genpareto.fit(e, floc=0)
    print(
        u, "search", round(scale, 2), round(shape, 3), "SciPy", round(s, 2), round(c, 3)
    )
    assert np.allclose([scale, shape], [s, c], atol=[0.02 * s, 0.015])
    f, n = np.sort(stats.genpareto.cdf(e, shape, 0, scale)), len(e)
    i = np.arange(1, n + 1)
    slow = -n - ((2 * i - 1) / n * (np.log(f) + np.log1p(-f[::-1]))).sum()
    assert np.isclose(slow, float(misfit(*padded(e), scale, shape)), atol=1e-6)

# the storm of 100 years at the line of the other pages, on the finer grid of tutorial 3.1's code
u = float(LINES[5])
peaks = storms(days, u)[0]
other = peak_level(
    peaks - u,
    YEARS,
    posterior(),
    jax.jit(gpd_return_level),
    period=SHARED["period"],
    rates=25,
    ends=ENDS,
)
other["level"] = np.add(other["level"], u)
assert np.allclose(fit["rows"][5]["level"], other["level"], rtol=0.02)
print(
    "level", np.round(fit["rows"][5]["level"], 1), "other grid", other["level"].round(1)
)

# the mean excess is a straight line for a generalised Pareto, with the slope ξ / (1 − ξ)
rng = np.random.default_rng(0)
x = stats.genpareto.rvs(0.2, scale=10, size=2_000_000, random_state=rng)
at = np.array([0, 20, 40])
mean = np.array([x[x > a].mean() - a for a in at])
assert np.allclose(mean, (10 + 0.2 * at) / 0.8, rtol=0.03), mean

# the truth of each climate, from many draws
for name in RULES["climates"]:
    z = size(name, rng.uniform(size=4_000_000))
    far = np.quantile(z, 1 - YEARS / RULES["storms"] / SHARED["period"])
    print(name, "draws", round(far, 1), "exact", round(truth(name), 1))
    assert abs(far / truth(name) - 1) < 0.03

for m in fit["made"]:
    seen, low, high = (np.array(m[k]) for k in ("seen", "low", "high"))
    assert ((low <= seen) & (seen <= high)).all()
    print(
        "from",
        m["line"],
        "a made-up plot goes as low somewhere in",
        round(m["as_low"], 2),
    )
print("all good")

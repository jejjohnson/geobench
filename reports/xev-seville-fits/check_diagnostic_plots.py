"""Checks of tutorial 6.3: the Gumbel fit and the largest gap against SciPy, and that the band holds the share of records that it promises."""

import json

import numpy as np
from fit_diagnostic_plots import (
    CONFIG,
    LAW,
    SHARE,
    band,
    fit_gev,
    fit_gumbel,
    ordinary,
    tests,
    value,
)
from laws import seville
from scipy.stats import genextreme, gumbel_r, kstest
from shared import HERE


fit = json.loads((HERE / "fits/diagnostic_plots.json").read_text())
y = seville().to_numpy()

ours, theirs = fit_gumbel(y[None])[0], gumbel_r.fit(y)
print("Gumbel", ours.round(4), "SciPy", np.round(theirs, 4))
assert np.allclose(ours[:2], theirs, atol=1e-3)

law = fit_gev(y[None])
gap = tests(y[None], law)["gap"][0]
theirs = kstest(y, genextreme(-law[0, 2], law[0, 0], law[0, 1]).cdf).statistic
print("largest gap", round(gap, 5), "SciPy", round(theirs, 5))
assert abs(gap - theirs) < 1e-6

rng = np.random.default_rng(CONFIG["seed"] + 1)  # other records than those of the band
edges = band(ordinary(len(y), fit_gev, rng)[2], SHARE)
again = ordinary(len(y), fit_gev, rng)[2]
held = ((again >= edges["low"]) & (again <= edges["high"])).all(1).mean()
print("new records that stay inside the band", held)
assert abs(held - SHARE) < 0.03

for name in ("gumbel", "normal", "trend"):
    case = fit["cases"][name]
    assert all(a <= b <= c for a, b, c in zip(case["low"], case["y"], case["high"]))
assert abs(value(0.99, LAW) - 46.72) < 0.1
print("all good")

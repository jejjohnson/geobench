"""Checks of the fit against other ways to the same numbers. Run by hand."""

import json

import numpy as np
import pandas as pd
from pyrox_xtreme.primitives import gev_log_prob, gev_return_level
from scipy.stats import genextreme
from seville import HERE, load


months, top, later = load()
fit = json.loads((HERE / "fits/fit.json").read_text())

# the yearly maxima, against NOAA's days and not months
days = pd.read_csv(HERE / "data/noaa.csv", parse_dates=["day"]).set_index("day").highest
assert np.allclose(days.groupby(days.index.year).max().reindex(top.index), top.highest)
assert (
    months.day[months.highest.notna()].dt.to_period("M")
    == months.index[months.highest.notna()].to_period("M")
).all()
print("the yearly maxima are those of NOAA's days")

# the law, against SciPy, whose c is −ξ
mu, sigma, xi = fit["best"]
law = genextreme(-xi, mu, sigma)
assert np.allclose(
    gev_log_prob(top.highest.to_numpy(), mu, sigma, xi), law.logpdf(top.highest)
)
assert np.isclose(float(gev_return_level(100.0, mu, sigma, xi)), law.isf(0.01))
print("the GEV is SciPy's")

# NUTS against the grid: medians and both ends
for name in ("location", "scale", "shape", "level"):
    print(name, np.round(fit["all"][name], 3), np.round(fit["grid"][name], 3))
assert np.allclose(fit["all"]["level"], fit["grid"]["level"], atol=0.12)
assert np.allclose(fit["all"]["shape"], fit["grid"]["shape"], atol=0.01)
c, loc, scale = genextreme.fit(top.highest)
print(
    "maximum likelihood:",
    round(loc, 2),
    round(scale, 2),
    round(-c, 3),
    "level",
    round(genextreme.isf(0.01, c, loc, scale), 2),
)
print("all good")

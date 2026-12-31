"""Checks of the fits against other ways to the same numbers. Run by hand."""

import json

import numpy as np
from rain import HERE, NAMES, level, load, survival
from scipy.stats import genextreme, norm


days, months, top = load()
fit = json.loads((HERE / "fits/fit.json").read_text())

# the yearly maxima, against NOAA's days and not AEMET's months
byday = days.rain.groupby(days.index.year)
assert np.allclose(byday.max(), top.rain) and (byday.idxmax() == top.day).all()
print("the yearly maxima are those of NOAA's days")

# the law, against SciPy, whose c is −ξ
mu, sigma, xi = fit["gev"]["best"]
assert np.isclose(
    level("gev", 100, mu, sigma, xi), genextreme.isf(0.01, -xi, mu, sigma)
)
assert np.isclose(
    survival("gev", 262.6, mu, sigma, xi), genextreme.sf(262.6, -xi, mu, sigma)
)
print("the GEV is SciPy's")

# NUTS against the grid, and the priors against none
for law in NAMES:
    print(
        law,
        "NUTS",
        np.round(fit[law]["levels"]["100"], 1),
        "grid",
        np.round(fit[law]["grid"]["level"], 1),
    )
    assert np.allclose(fit[law]["levels"]["100"], fit[law]["grid"]["level"], rtol=0.01)
    assert np.isclose(
        fit[law]["storm"]["averaged"], fit[law]["grid"]["averaged"], rtol=0.05
    )
c, loc, scale = genextreme.fit(top.rain)
print(
    "maximum likelihood: shape",
    round(-c, 3),
    "level",
    round(genextreme.isf(0.01, c, loc, scale), 1),
    "| normal level",
    round(norm.isf(0.01, *norm.fit(top.rain)), 1),
)
print("all good")

"""Checks of the numbers of tutorial 4.4 against other ways to them. Run by hand."""

import json

import numpy as np
from fit_weibull import likely
from laws import CONFIG, HERE, NAMES, best, ceiling
from pyrox_xtreme.distributions import WeibullType3GEVD
from scipy.stats import weibull_max


fit = json.loads((HERE / "fits/weibull.json").read_text())
types = json.loads((HERE / "fits/types.json").read_text())
y = np.array(fit["maxima"])

# the fast search against the one of tutorial 4.1, on all years and on those up to 1994
for n in (44, len(y)):
    assert np.allclose(likely(y[:n]), best(y[:n])["best"], atol=2e-3)

# the finer grid gives the posterior of 4.1
assert np.allclose(fit["levels"][str(CONFIG["period"])], types["all"]["level"], atol=0.03)
print("ceiling: grid", np.round(fit["ends"]["ceiling"], 1))

# the law as a Weibull law of the distance to the ceiling
place, scale, shape = fit["law"]
top = place - scale / shape
v = np.linspace(38, top - 0.1, 50)
theirs = weibull_max.logpdf(v, -1 / shape, loc=top, scale=top - place)
assert np.allclose(theirs, np.asarray(WeibullType3GEVD(place, scale, shape).log_prob(v)))
near = weibull_max.sf(top - 1, -1 / shape, loc=top, scale=top - place)
print(f"within one degree of the ceiling once in {1 / near:,.0f} years, and the fit says {fit['near']:,.0f}")

# below ξ = −1 each time the ceiling comes ten times closer, the likelihood gains (1 − 1/|ξ|) log 10
shape, scores = -1.5, []
for away in (1e-8, 1e-9):
    width = np.mean((y.max() + away - y) ** (1 / -shape)) ** -shape
    scores.append(weibull_max.logpdf(y, -1 / shape, loc=y.max() + away, scale=width).sum())
assert abs(scores[1] - scores[0] - (1 + 1 / shape) * np.log(10)) < 1e-3

# the ceilings of the made-up records
made = fit["made"]
assert abs(made["truth"] - float(ceiling(np.array(41.7), np.array(1.7), np.array(-0.22)))) < 1e-9
assert NAMES == ("location", "scale", "shape")
print("all good")

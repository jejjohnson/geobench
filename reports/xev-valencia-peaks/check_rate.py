"""Checks of the numbers of tutorial 5.3 against other ways to them. Run by hand."""

import json

import numpy as np
from fit_rate import CONFIG, level
from peaks import HERE, YEARS, rain, storms
from pyrox_xtreme.primitives import gpd_return_level
from scipy import stats


fit = json.loads((HERE / "fits/rate.json").read_text())
other = json.loads((HERE / "fits/choice.json").read_text())
rate, scale, shape = fit["curve"]["middle"]
rng = np.random.default_rng(0)

# the level against made-up years: storms by a Poisson law, sizes by SciPy
many = rng.poisson(rate, 400_000)
year = np.repeat(np.arange(len(many)), many)
size = fit["line"] + stats.genpareto.rvs(
    shape, scale=scale, size=many.sum(), random_state=rng
)
for t in (2, 10, 100):
    z = float(level(fit["line"], t, rate, scale, shape))
    over = size > z
    years = len(np.unique(year[over])) / len(many)
    print(
        f"{t} years: {z:.1f} mm, made once in {len(many) / over.sum():.2f} years, in {100 * years:.1f} % of them, formula {100 * -np.expm1(-1 / t):.1f} %"
    )
    assert abs(len(many) / over.sum() / t - 1) < 0.05
    assert abs(years / -np.expm1(-1 / t) - 1) < 0.05

# the same level as tutorial 5.2 at this line, from another grid and equal steps of the rate
print(
    "5.2",
    np.round(other["rows"][5]["level"], 1),
    "5.3",
    np.round(fit["table"]["both"][6], 1),
)
assert np.allclose(other["rows"][5]["level"], fit["table"]["both"][6], rtol=0.015)
# a year in place of a number of storms: what goes wrong
print(
    "years where storms belong",
    round(fit["line"] + float(gpd_return_level(100, scale, shape))),
)

# storms and years, and the count of storms a year against a Poisson law
days = rain()
peaks, place = storms(days, fit["line"])
when = days.time.dt.year.values[place]
for z in (60, 100):
    up = peaks > z
    n = up.sum()
    some = len(np.unique(when[up]))
    print(
        z,
        "mm:",
        n,
        "storms in",
        some,
        "years,",
        round(100 * some / YEARS),
        "%, formula",
        round(100 * -np.expm1(-n / YEARS)),
        "%",
    )
c = np.array(fit["counts"]["all"])
print(
    "years without a storm",
    (c == 0).sum(),
    "expected",
    round(YEARS * np.exp(-c.mean()), 1),
    "variance over mean",
    round(c.var(ddof=1) / c.mean(), 2),
)
assert CONFIG["rare"] == np.round(peaks.max(), 1)
for h in fit["halves"].values():
    assert all(r["said"][1] <= r["seen"] <= r["said"][2] for r in h["rows"])
print("all good")

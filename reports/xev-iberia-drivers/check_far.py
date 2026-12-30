"""Checks of the numbers of tutorial 7.3 against other ways to them. Run by hand."""

import json

import numpy as np
from fit_far import CONFIG, FIRST, LAST, YEARS, lagged, made_up, pacific
from laws import HERE
from scipy.optimize import minimize
from scipy.stats import genextreme, spearmanr


fit = json.loads((HERE / "fits/far.json").read_text())
rain, index = np.array(fit["rain"]), np.array(fit["autumn"]["index"])
water = pacific()
one = water.loc["1997-06":"1997-08"].mean()
print("summer of 1997:", one, index[1997 - FIRST])
assert np.isclose(one, index[1997 - FIRST])
assert np.isclose(
    lagged(water, 11, [0])[1997 - FIRST, 0], water.loc["1997-09":"1997-11"].mean()
)

# the most likely effect in Seville by SciPy, without a prior, for all years and for the halves
z = rain / fit["unit"]


def most_likely(seen):
    loss = lambda v: (
        -genextreme.logpdf(
            z[seen], -v[3], v[0] + v[1] * index[seen], np.exp(v[2])
        ).sum()
    )
    return minimize(
        loss, [0.8, 0.0, -0.7, 0.0], method="Nelder-Mead", options=dict(maxiter=5000)
    ).x


late = CONFIG["halves"] <= YEARS
for name, seen in (("all", late | True), ("first", ~late), ("second", late)):
    print(
        name,
        "most likely effect",
        round(most_likely(seen)[1], 2),
        "rank correlation",
        spearmanr(index[seen], rain[seen]),
    )
print("ours", fit["autumn"]["effect"][CONFIG["lag"]], fit["autumn"]["halves"])

# made-up series have the spread of the waves of the Atlantic, and no correlation with it on average
slow = np.array(fit["atlantic"]["water"])
made = made_up(slow, np.random.default_rng(3))
print(
    "made-up series against the Atlantic:",
    np.mean(made @ (slow - slow.mean())) / slow.std() / len(slow),
)
lag1 = lambda s: np.corrcoef(s[1:], s[:-1])[0, 1]
print(
    "year to year:",
    lag1(slow),
    np.mean([lag1(s) for s in made]),
    "heat",
    lag1(np.array(fit["heat"])),
    "rain",
    lag1(rain),
)
print("years", FIRST, LAST)
print("rain", " ".join(f"{t:.1f}" for t in rain))
print("pacific", " ".join(f"{t:.2f}" for t in index))
print("heat", " ".join(f"{t:.1f}" for t in fit["heat"]))
print("atlantic", " ".join(f"{t:.2f}" for t in slow))
print("globe", " ".join(f"{t:.2f}" for t in fit["atlantic"]["globe"]))
order = np.argsort(rain)[::-1][:8]
print([(int(YEARS[i]), round(rain[i], 0), round(index[i], 1)) for i in order])
print(
    "autumns above 100 mm by half and by the sign of the Pacific",
    [
        (
            int(((rain > 100) & h & (index > 0)).sum()),
            int((h & (index > 0)).sum()),
            int(((rain > 100) & h & (index <= 0)).sum()),
            int((h & (index <= 0)).sum()),
        )
        for h in (~late, late)
    ],
)

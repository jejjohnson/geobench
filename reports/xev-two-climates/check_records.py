"""Checks of the numbers of tutorial 9.3 by drawing records at random. Run by hand."""

import json

import numpy as np
from climates import HERE
from fit_records import CONFIG, FIRST, RANK, SPAN, drifting, fell, seville, to_come
from maps import YEARS, warming
from scipy.stats import genextreme, norm


fit = json.loads((HERE / "fits/records.json").read_text())
rng = np.random.default_rng(5)
n = len(SPAN)

# any law gives 1/k, and the count of records has the exact law
z = fell(rng.gamma(0.7, size=(n, 40000)))
assert np.allclose(z.mean(1), RANK, atol=0.01)
found = np.bincount(z.sum(0), minlength=16)[:16] / z.shape[1]
assert np.allclose(found, fit["years"]["still"], atol=0.01)

# a Gumbel that drifts
for drift in (0.013, 0.2):
    y = rng.gumbel(size=(n, 40000)) + drift * np.arange(n)[:, None]
    found = fell(y).mean(1)
    assert np.allclose(found, drifting(drift, np.arange(1, n + 1)), atol=0.012)
    print(
        "drift",
        drift,
        "last ten years",
        found[-10:].mean(),
        drifting(drift, np.arange(n - 9, n + 1)).mean(),
    )

# the chance of records to come, against every path of three years with three kinds of weather
weather, now, best = np.array([0.1, 0.3, 0.7]), np.array([40.2, 40.4, 40.2]), 40.5
paths = np.array(np.meshgrid(*[weather + m for m in now], indexing="ij")).reshape(3, -1)
beaten = fell(np.vstack([np.full(paths.shape[1], best), paths]))[1:].mean(1)
assert np.allclose(to_come(best, weather, now), beaten)

# the forecast of 2000 for the dates, with a normal law in place of the weather that was seen, drawn at random
table = np.delete(seville(), CONFIG["leap"], axis=1)
x = warming()[np.isin(YEARS, SPAN)]
early = CONFIG["split"] > SPAN
first, warm = table[early], x - x[early].mean()
mean = np.nanmean(first, 0)
slope = np.nansum((first - mean) * warm[early][:, None], 0) / (warm[early] ** 2).sum()
k = CONFIG["window"]
around = (np.arange(365)[:, None] + np.arange(-k, k + 1)) % 365
slope, middle = slope[around].mean(1), mean[around].mean(1)
size = np.array(
    [np.nanstd((first - middle - slope * warm[early][:, None])[:, a]) for a in around]
)
for side, sign in (("hot", 1), ("cold", -1)):
    total = []
    for _ in range(300):
        later = (
            middle
            + slope * warm[~early][:, None]
            + size * norm.rvs(size=((~early).sum(), 365), random_state=rng)
        )
        whole = sign * np.vstack([first, later])
        total.append(fell(whole)[~early].sum())
    print(
        side,
        "normal weather",
        np.mean(total),
        "as fitted",
        sum(fit["foreseen"][f"{side}_moving"]),
        "came",
        fit["foreseen"]["came"][side],
    )

y = np.array(fit["years"]["maxima"])
c, loc, scale = genextreme.fit(y)
print(
    "GEV that stands still: chance above the record",
    genextreme.sf(y.max(), c, loc, scale),
    "1/(n+1)",
    1 / (n + 1),
)
hot = fit["calendar"]
by = {k: np.array(hot[k]["by_year"]) for k in ("hot", "cold")}
print(
    "last 5 years",
    {k: v[-5:] for k, v in by.items()},
    "ratio",
    by["hot"][-5:].sum() / by["cold"][-5:].sum(),
    hot["ratio_still"][-1],
)
print(
    "equal to the record",
    hot["hot"]["equal"],
    hot["cold"]["equal"],
    "first year",
    FIRST,
)

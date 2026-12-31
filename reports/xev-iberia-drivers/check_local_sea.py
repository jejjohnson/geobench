"""Checks of the numbers of tutorial 7.6 against other ways to them. Run by hand."""

import json

import numpy as np
import pandas as pd
from fit_local_sea import CONFIG, record
from laws import HERE
from scipy.optimize import minimize
from scipy.stats import genextreme


fit = json.loads((HERE / "fits/local_sea.json").read_text())
table, _ = record()
LOW = CONFIG["low"]


def most_likely(t, columns=("sea",), start=None):
    """The most likely effects by SciPy, without a prior: % for 1 °C."""
    y, x = t.y.to_numpy(), t[list(columns)].to_numpy()
    x = x - x.mean(0)

    def loss(v):
        by = np.exp(x @ v[3:])
        law = genextreme(-v[2], v[0] * by, np.exp(v[1]) * by)
        logs = np.where(y > LOW, law.logpdf(np.maximum(y, LOW)), law.logcdf(LOW))
        return -logs.sum() if np.isfinite(logs).all() else 1e10

    start = [0.5, -0.8, 0.2] + [0.0] * len(columns) if start is None else start
    best = minimize(loss, start, method="Nelder-Mead", options=dict(maxiter=5000))
    return best.x


percent = lambda v: 100 * np.expm1(v)
city = table[table.station_id == CONFIG["city"]]
print("Valencia", percent(most_likely(city)[3:]), fit["one"]["sea"]["effects"]["sea"])
coast = most_likely(table)
print("coast", percent(coast[3:]), fit["coast"]["sea"]["effects"]["sea"])
both = percent(most_likely(table, ["sea", "globe"])[3:])
print("next to the globe", both, fit["coast"]["both"]["effects"])

# the range from whole years drawn again, instead of the vote
rng = np.random.default_rng(CONFIG["seed"])
years = {t: g for t, g in table.groupby("year")}
again = []
for _ in range(100):
    drawn = rng.choice(list(years), len(years))
    again.append(
        percent(most_likely(pd.concat([years[t] for t in drawn]), start=coast)[3])
    )
print("years drawn again, 5, 50 and 95 %", np.percentile(again, [5, 50, 95]))

# the wettest day of every month of Valencia, from the gauge's own table
top = city.sort_values("top").tail(3)[["year", "month", "top", "sea"]]
print(top)

"""Checks of the numbers of tutorial 5.4 against other ways to them. Run by hand."""

import json

import jax.numpy as jnp
import numpy as np
from fit_poisson_gev import CONFIG, NAMES, level, new_grid, points
from peaks import HERE, YEARS, line_of, rain, storms
from pyrox_xtreme.primitives import gev_point_process_log_prob
from scipy import stats


fit = json.loads((HERE / "fits/poisson_gev.json").read_text())
days = rain()
u = line_of(days)
peaks, place = storms(days, u)
size = days.size

# one step for all quiet days, against the library on every day of the record
law = dict(location=52.0, scale=26.0, shape=0.25)
series = np.zeros(size)
series[place] = peaks
whole = float(
    gev_point_process_log_prob(
        jnp.asarray(series), u, *law.values(), steps_per_block=CONFIG["day"]
    )
)
one = new_grid({k: (v, v, 1) for k, v in law.items()})
short = float(points(one, peaks, u, size)[0])
print("every day", round(whole, 6), "one step for the quiet days", round(short, 6))
assert np.isclose(whole, short)


def apart(m, s, x):
    """A Poisson count and a generalised Pareto for the excess, by SciPy."""
    rate, sigma = (1 + x * (u - m) / s) ** (-1 / x), s + x * (u - m)
    n = len(peaks)
    return (
        stats.poisson.logpmf(n, rate * size / CONFIG["day"])
        + stats.genpareto.logpdf(peaks - u, x, 0, sigma).sum()
    )


def together(m, s, x):
    return float(
        points(
            new_grid({"location": (m, m, 1), "scale": (s, s, 1), "shape": (x, x, 1)}),
            peaks,
            u,
            size,
        )[0]
    )


gaps = [
    together(*v) - apart(*v) for v in ((52, 26, 0.25), (60, 33, 0.1), (45, 22, 0.4))
]
print("together − apart, at three laws", np.round(gaps, 6))
assert np.ptp(gaps) < 1e-6

# the same level as 5.3, whose prior is on the rate and the tail
other = json.loads((HERE / "fits/rate.json").read_text())
print(
    "5.3",
    np.round(other["table"]["both"][6], 1),
    "5.4",
    np.round(fit["ways"]["points"]["level"], 1),
)
assert np.allclose(other["table"]["both"][6], fit["ways"]["points"]["level"], rtol=0.02)
for run in fit["chains"]:
    print(run["blocks"], "blocks, chains", np.round(run["level"], 1))
    assert run["diverging"] == 0
    assert np.allclose(run["level"], fit["ways"]["points"]["level"], rtol=0.05)

# the made-up truth, from draws of the largest of 100 years
m, s, x = (CONFIG["made"][k] for k in NAMES)
top = stats.genextreme.rvs(
    -x, m, s, size=(200_000, 100), random_state=np.random.default_rng(0)
).max(1)
print(
    "truth",
    round(fit["made"]["truth"], 1),
    "from draws",
    round(float(np.quantile(top, np.exp(-1))), 1),
)
assert np.isclose(np.quantile(top, np.exp(-1)), level(100, m, s, x), rtol=0.01)
assert len(fit["maxima"]) == YEARS
print("all good")

"""A climate like that of València whose laws are known, records drawn from it, and what each line says about them."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from pyrox_xtreme.primitives import gev_log_prob, gev_return_level
from scipy.optimize import brentq, minimize
from scipy.stats import genpareto
from thresholds import CONFIG as KEPT
from thresholds import ENDS, as_array, level, lines, on_grid, rain

from geobench.tutorials.grids import weighted_quantiles
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(Path(__file__).with_name("judge.py"))
DAYS = rain().to_series()


def climate():
    """The days of each month below its line, the line, the scale of the days above it, and one shape for all months: the most likely ones."""
    months = [d.dropna().to_numpy() for _, d in DAYS.groupby(DAYS.index.month)]
    u = np.array([np.quantile(d, CONFIG["tail"]) for d in months])
    over = [d[d > v] - v for d, v in zip(months, u, strict=True)]

    def off(p):
        laws = zip(over, np.exp(p[:-1]), strict=True)
        return -sum(genpareto.logpdf(e, p[-1], scale=s).sum() for e, s in laws)

    start = [*(np.log(e.mean()) for e in over), 0.1]
    found = minimize(
        off,
        start,
        method="Nelder-Mead",
        options=dict(maxiter=40000, maxfev=40000, adaptive=True),
    )
    below = [d[d <= v] for d, v in zip(months, u, strict=True)]
    return below, u, np.exp(found.x[:-1]), float(found.x[-1])


BELOW, U, SCALE, SHAPE = climate()
MONTH = DAYS.index.month.to_numpy() - 1
CELLS = on_grid(CONFIG["grid"])


def truth():
    """The rain that is passed once in 100 years, mm."""
    rate = np.bincount(MONTH, minlength=12) / len(np.unique(DAYS.index.year))
    rate = rate * (1 - CONFIG["tail"])

    def more(z):
        return (rate * genpareto.sf(z - U, SHAPE, scale=SCALE)).sum()

    return brentq(lambda z: more(z) - 1 / KEPT["period"], U.max(), 5000)


def made(rng):
    """One record: every day is drawn alone, from the law of its month."""
    x = np.empty(len(MONTH))
    for m in range(12):
        here = np.flatnonzero(MONTH == m)
        above = rng.random(len(here)) > CONFIG["tail"]
        x[here] = rng.choice(BELOW[m], len(here))
        x[here[above]] = U[m] + genpareto.rvs(
            SHAPE, scale=SCALE[m], size=above.sum(), random_state=rng
        )
    return pd.Series(x, DAYS.index)


GEV = [
    jnp.asarray(a.ravel())
    for a in np.meshgrid(
        *(np.linspace(*CONFIG["gev"][k]) for k in ("location", "scale", "shape"))
    )
]


@jax.jit
def _of_maxima(y):
    place, width, shape = GEV
    prior = CONFIG["gev"]["prior"]
    start = -0.5 * (
        ((place - prior["centre"]) / prior["reach"]) ** 2
        + (width / KEPT["prior"]["spread"]) ** 2
        + (shape / KEPT["prior"]["shape"]) ** 2
    )
    add = jax.lax.scan(lambda t, v: (t + gev_log_prob(v, *GEV), None), start, y)[0]
    return jax.nn.softmax(add)


def yearly(record):
    """The same level from the wettest day of each year."""
    top = record.groupby(record.index.year).max().to_numpy()
    levels = np.asarray(gev_return_level(float(KEPT["period"]), *GEV))
    return weighted_quantiles(levels, np.asarray(_of_maxima(jnp.asarray(top))), ENDS)


def ask_all(first, many):
    """The median and the two ends of every way, for some records in a row."""
    told = [ask(seed) for seed in range(first, first + many)]
    return {name: [t[name] for t in told] for name in told[0]}


def ask(seed):
    """The median and the two ends of every way, for one record."""
    record = made(np.random.default_rng([CONFIG["seed"], seed]))
    days = as_array(record)
    found = {k: v.values for k, v in lines(days, CONFIG["lines"]).items()}
    found |= {str(u): np.full(len(record), float(u)) for u in CONFIG["constants"]}
    out = {k: level(days.values, v, CELLS)[0][0] for k, v in found.items()}
    return out | dict(maxima=yearly(record).tolist())

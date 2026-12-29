"""Does a narrower range still hold the truth? Hot seasons are simulated whose 100-year level is known, and fitted with one to ten values of each year. Writes `fits/judged.json`."""

import json

import jax
import jax.numpy as jnp
import numpy as np
from maxima import CONFIG as KEPT
from maxima import HERE, NAMES, level, load, log_density, on_grid
from scipy.signal import lfilter
from scipy.stats import genpareto, norm

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
FIT = read_settings(HERE / "fit.py")


class Climate:
    """Hot seasons like those of Seville: the mean and spread of each day of the year, the law of the anomalies, and a memory from one day to the next. Every year is like the others."""

    def __init__(self, days):
        when = days.time.dt.dayofyear.values
        hot = (when >= CONFIG["hot"][0]) & (when <= CONFIG["hot"][1])
        t, y = when[hot].astype(float), days.values[hot]
        mean = np.polynomial.Polynomial.fit(t, y, CONFIG["waves"])
        spread = np.polynomial.Polynomial.fit(
            t, (y - mean(t)) ** 2, CONFIG["waves"] // 2
        )
        self.day = np.arange(CONFIG["hot"][0], CONFIG["hot"][1] + 1.0)
        self.mean, self.sd = mean(self.day), np.sqrt(spread(self.day))
        self.sorted = np.sort((y - mean(t)) / np.sqrt(spread(t)))
        self.start = np.quantile(self.sorted, CONFIG["tail"])
        self.shape, _, self.scale = genpareto.fit(
            self.sorted[self.sorted > self.start] - self.start, floc=0
        )

    def anomaly(self, u):
        """The anomaly that a share u of the days stays below: of the record, and a generalised Pareto law at the top."""
        middle = np.interp(
            u, (np.arange(len(self.sorted)) + 0.5) / len(self.sorted), self.sorted
        )
        rest = np.maximum(u - CONFIG["tail"], 0) / (1 - CONFIG["tail"])
        return np.where(
            rest > 0,
            self.start + genpareto.ppf(rest, self.shape, scale=self.scale),
            middle,
        )

    def seasons(self, years, rng):
        """Days, °C: (years, day)."""
        a, early = CONFIG["memory"], CONFIG["settle"]
        steps = rng.standard_normal((years, early + len(self.day))) * np.sqrt(1 - a**2)
        return self.mean + self.sd * self.anomaly(
            norm.cdf(lfilter([1], [1, -a], steps, axis=1)[:, early:])
        )


def largest_of(y, r, apart=1):
    """The r largest values of each row, and their places. If they have to be some days apart, only a day that is hotter than its two neighbours counts, as in `maxima.spells`, which is a few times slower on this many years (`check.py` compares the two)."""
    left, rows, place = y.copy(), np.arange(len(y)), np.arange(y.shape[1])
    if apart > 1:
        around = np.pad(y, ((0, 0), (1, 1)), constant_values=-np.inf)
        left[(y <= around[:, :-2]) | (y <= around[:, 2:])] = -np.inf
    found, at = np.empty((len(y), r)), np.empty((len(y), r), int)
    for k in range(r):
        at[:, k] = left.argmax(1)
        found[:, k] = left[rows, at[:, k]]
        left[np.abs(place - at[:, k][:, None]) < apart] = -np.inf
    return found, at


def intervals():
    """A compiled function from the r largest values of each year to the median and the two ends of the 100-year level, for each r."""
    grid = on_grid(CONFIG["grid"])
    cells = [jnp.asarray(grid.cells[k], "f4") for k in NAMES]
    levels = level(FIT["period"], *(grid.cells[k] for k in NAMES))
    order, prior = jnp.argsort(levels), jnp.asarray(grid.prior, "f4")
    sorted_levels, tail = jnp.asarray(levels, "f4")[order], (1 - FIT["inside"]) / 2

    @jax.jit
    def ask(tops):
        start = jnp.zeros((tops.shape[1], len(prior)), "f4")
        total = jax.lax.scan(
            lambda t, row: (t + log_density(row, *cells), None), start, tops
        )[0]
        w = jax.nn.softmax(total + prior, axis=1)[:, order]
        at = jnp.cumsum(w, 1) - 0.5 * w
        return jax.vmap(
            lambda a: jnp.interp(
                jnp.array([0.5, tail, 1 - tail], "f4"), a, sorted_levels
            )
        )(at)

    return ask


if __name__ == "__main__":
    climate, rng, r = (
        Climate(load()),
        np.random.default_rng(CONFIG["seed"]),
        max(CONFIG["orders"]),
    )
    tops, near = [], []
    for done in range(0, CONFIG["many"], 10000):  # in parts, to save memory
        years = min(10000, CONFIG["many"] - done)
        found, at = largest_of(climate.seasons(years, rng), r)
        tops.append(found)
        near.append(np.abs(at[:, 0] - at[:, 1]) == 1)
    tops = np.concatenate(tops)
    truth = float(np.quantile(tops[:, 0], 1 - 1 / FIT["period"]))
    out = dict(
        truth=truth,
        average=tops.mean(0).tolist(),
        spread=float(tops[:, 0].std()),
        neighbours=float(np.mean(near)),
    )
    ask, said = intervals(), {"days": [], "spells": []}
    for _ in range(CONFIG["records"]):
        y = climate.seasons(CONFIG["years"], rng)
        for name, apart in (("days", 1), ("spells", KEPT["apart"])):
            said[name].append(ask(jnp.asarray(largest_of(y, r, apart)[0], "f4")))
    for name, all_of in said.items():
        middle, low, high = np.moveaxis(np.array(all_of), 2, 0)
        out[name] = {
            str(k): dict(
                inside=float(((low <= truth) & (truth <= high))[:, k - 1].mean()),
                above=float((high < truth)[:, k - 1].mean()),
                off=float(np.median(middle[:, k - 1]) - truth),
                error=float(np.sqrt(((middle[:, k - 1] - truth) ** 2).mean())),
                width=float(np.median((high - low)[:, k - 1])),
            )
            for k in CONFIG["orders"]
        }
    (HERE / "fits/judged.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))

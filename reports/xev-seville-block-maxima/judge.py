"""Does a narrower range still hold the truth? Hot seasons are simulated whose 100-year level is known, and fitted with one to ten values of each year. Writes `fits/judged.json`."""

import json

import jax
import jax.numpy as jnp
import numpy as np
from maxima import CONFIG as KEPT
from maxima import HERE, NAMES, level, load, log_density, on_grid

from geobench.tutorials.climate import SimulatedClimate
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
FIT = read_settings(HERE / "fit.py")


def climate_of(days):
    """Hot seasons like those of Seville, with a memory from one day to the next. Every year is like the others."""
    return SimulatedClimate(
        days.time.dt.dayofyear.values,
        days.values,
        season=CONFIG["hot"],
        waves=CONFIG["waves"],
        tail=CONFIG["tail"],
        memory=CONFIG["memory"],
        settle=CONFIG["settle"],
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
        climate_of(load()),
        np.random.default_rng(CONFIG["seed"]),
        max(CONFIG["orders"]),
    )
    tops, near = [], []
    for done in range(0, CONFIG["many"], 10000):  # in parts, to save memory
        years = min(10000, CONFIG["many"] - done)
        found, at = largest_of(climate.draw(years, rng), r)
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
        y = climate.draw(CONFIG["years"], rng)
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

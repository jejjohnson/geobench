"""Tutorial 8.5: what a return level means when the location of the law moves, in Madrid and in every cell of Iberia. The level of a year, the level that is passed once in a window of years, and the level that is passed with a small chance in a window. How often levels from earlier years were passed in the years that came. Writes `fits/moving_levels.json` and `fits/moving_levels.npz`."""

import json

import jax
import jax.numpy as jnp
import numpy as np
from iberia import MODELS, cell_of, cells, level, numbers, three_lines
from laws import ENDS
from moving import HERE, posterior, quantiles, told, worth
from pyrox_xtreme.primitives import (
    gev_survival,
    nonstationary_return_level,
)
from trends import decades

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
KEY, PERIOD = jax.random.key(CONFIG["seed"]), CONFIG["period"]


def solved(rises, low=CONFIG["bracket"][0], high=CONFIG["bracket"][1]):
    """Where an increasing function crosses zero, by halving the interval."""

    def halve(_, ends):
        middle = 0.5 * (ends[0] + ends[1])
        over = rises(middle) > 0
        return jnp.where(over, ends[0], middle), jnp.where(over, middle, ends[1])

    ends = jax.lax.fori_loop(0, CONFIG["halvings"], halve, (low, high))
    return 0.5 * (ends[0] + ends[1])


def laws_of(draws, x):
    """Location, scale and shape for each draw and each year: (draw, year)."""
    return jax.vmap(lambda t: numbers(draws, t), out_axes=1)(jnp.asarray(x))


def passed_once(law, times=1.0):
    """The level that the years pass so many times on average, also over the draws."""
    return solved(lambda z: times - gev_survival(z, *law).mean(0).sum())


def held(z, law):
    """How likely it is that no year passes z, over the draws."""
    return jnp.exp(jnp.log1p(-gev_survival(z, *law)).sum(1)).mean()


def passed_rarely(law, chance=CONFIG["chance"]):
    """The level that the years pass at least once with a small chance, also over the draws."""
    return solved(lambda z: held(z, law) - (1 - chance))


def picked(draws, w, many, key):
    """Equal draws from the weighted ones."""
    return draws[jax.random.choice(key, len(w), (many,), p=w)]


def one_cell(years, y):
    """Madrid: the levels of single years and of windows, with the law that moves and the one that stands still."""
    out, middle = {}, years.mean()
    first, last = CONFIG["window"]
    span = np.arange(years[0], last + 1)
    for name in ("still", "place"):
        law = three_lines(years, middle, MODELS[name])
        draws, w = posterior(jnp.asarray(y), law, CONFIG["draws"], KEY)
        some = picked(draws, w, CONFIG["draws_window"], KEY)
        at = lambda t: float(decades(t, middle))
        row = dict(worth=float(worth(w)), lives=[])
        row["slope"] = told(draws[:, 1], w)
        row["yearly"] = [told(level(PERIOD, draws, at(t)), w) for t in span]
        for many in range(*CONFIG["lives"]):
            law = laws_of(some, decades(np.arange(first, first + many), middle))
            row["lives"].append(
                dict(
                    years=many,
                    once=float(passed_once(law)),
                    rarely=float(passed_rarely(law)),
                )
            )
        # one level for each draw, as the function of pyrox-xtreme gives it
        x = decades(np.arange(first, last + 1), middle)
        law = laws_of(some, x)
        each = nonstationary_return_level(float(len(x)), *law, time_axis=1)
        row["each"] = np.quantile(each, ENDS).tolist()
        # the 100-year level of the climate of the first year, in all the others
        old = level(PERIOD, some, at(span[0]))
        chance = lambda t: gev_survival(old, *numbers(some, at(t)))
        row["old"] = [np.quantile(chance(t), ENDS).tolist() for t in span]
        row["average"] = [float(chance(t).mean()) for t in span]
        # a level built for a slope that goes on, if the slope is another one after the last year
        build, now = passed_rarely(law), at(years[-1])
        row["bends"] = []
        for share in np.linspace(*CONFIG["bends"][:2], int(CONFIG["bends"][2])):
            law = laws_of(some, now + share * (x - now))
            row["bends"].append(
                dict(
                    share=float(share),
                    chance=float(1 - held(build, law)),
                    rarely=float(passed_rarely(law)),
                )
            )
        out[name] = row
    return out


def each(fit, tops):
    keys = jax.random.split(KEY, len(tops))
    found = jax.lax.map(
        lambda a: fit(*a), (jnp.asarray(tops), keys), batch_size=CONFIG["batch"]
    )
    return jax.tree.map(np.asarray, found)


def everywhere(years, tops):
    """In each cell: the level of the first and the last year, and the level for the window."""
    middle, out = years.mean(), {}
    x = decades(np.arange(CONFIG["window"][0], CONFIG["window"][1] + 1), middle)
    begin, end = decades(years[[0, -1]], middle)
    for name in ("still", "place"):
        law = three_lines(years, middle, MODELS[name])

        def fit(y, key, law=law):
            draws, w = posterior(y, law, CONFIG["draws_map"], key)
            window = laws_of(picked(draws, w, CONFIG["draws_level"], key), x)
            q = lambda v: quantiles(v, w, ENDS)
            old = level(PERIOD, draws, begin)
            return dict(
                now=q(level(PERIOD, draws, end)),
                begin=q(old),
                rarely=passed_rarely(window),
                once=passed_once(window),
                old=q(gev_survival(old, *numbers(draws, end))),
                worth=worth(w),
            )

        out[name] = each(fit, tops)
    return out


def later(years, tops):
    """Fit until a year, build for the next ones, and count: how often was the level passed that should be passed once, and was the one that should hold with a chance of 90 % passed at all?"""
    out = {}
    for split in CONFIG["splits"]:
        known = years <= split
        asked = (years > split) & (years <= split + CONFIG["next"])
        middle = years[known].mean()
        x = decades(years[asked], middle)
        for name in ("still", "place"):
            law = three_lines(years[known], middle, MODELS[name])

            def fit(y, key, law=law, x=x):
                draws, w = posterior(y, law, CONFIG["draws_map"], key)
                window = laws_of(picked(draws, w, CONFIG["draws_level"], key), x)
                return passed_once(window), passed_rarely(window)

            once, rarely = each(fit, tops[:, known])
            came = tops[:, asked]
            out[f"{name}_{split}"] = dict(
                times=(came > once[:, None]).sum(1),
                broken=(came > rarely[:, None]).any(1),
            )
    return out


if __name__ == "__main__":
    where = cells()
    years, tops = where.years, where.maxima
    here = cell_of(where, CONFIG["place"])
    out = dict(maxima=tops[here].tolist(), cell=one_cell(years, tops[here]))
    for name, r in out["cell"].items():
        print(name, "worth", int(r["worth"]), "slope", np.round(r["slope"], 2))
        span = [0, 25, 50, 75, 125]
        for k in ("yearly", "old"):
            print("   ", k, np.round(np.array(r[k])[span], 3).tolist())
        print("    each", np.round(r["each"], 1))
        for row in (*r["lives"], *r["bends"]):
            print("   ", {k: round(v, 2) for k, v in row.items()})
    found = everywhere(years, tops)
    for name, r in found.items():
        print(name, "worth", np.percentile(r["worth"], [0, 1, 50]).round())
        for k in ("begin", "now", "once", "rarely", "old"):
            v = r[k] if r[k].ndim == 1 else r[k][:, 0]
            print("   ", k, np.percentile(v, [5, 50, 95]).round(3))
    lift = found["place"]["rarely"] - found["still"]["rarely"]
    print("lift", np.percentile(lift, [5, 50, 95]).round(2))
    seen = later(years, tops)
    for k, r in seen.items():
        print(
            k,
            "times",
            r["times"].mean().round(2),
            "broken",
            r["broken"].mean().round(3),
        )
    kept = {f"{k}_{q}": v for k, r in (found | seen).items() for q, v in r.items()}
    np.savez_compressed(
        HERE / "fits/moving_levels.npz", **{k: v.astype("f4") for k, v in kept.items()}
    )
    (HERE / "fits/moving_levels.json").write_text(json.dumps(out))

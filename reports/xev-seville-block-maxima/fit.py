"""What is kept of 72 years in Seville, and what the kept values say. Writes `fits/fit.json`."""

import json

import jax.numpy as jnp
import numpy as np
import pandas as pd
from maxima import CONFIG as KEPT
from maxima import HERE, NAMES, largest, level, load, on_grid, spells
from pyrox_xtreme.extraction import temporal_block_maxima
from pyrox_xtreme.primitives import gev_cdf
from scipy.stats import genextreme

from geobench.tutorials.grids import weighted_quantiles
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
T, ENDS = (
    CONFIG["period"],
    (0.5, (1 - CONFIG["inside"]) / 2, (1 + CONFIG["inside"]) / 2),
)
SEASONS = {12: "winter", 3: "spring", 6: "summer", 9: "autumn"}
CURVE = np.unique(
    [*np.geomspace(*CONFIG["curve"], CONFIG["kept"]), T]
)  # return periods, years


def three(v, w=None):
    """Median, and the two ends of the interval."""
    return (
        np.quantile(v, ENDS) if w is None else weighted_quantiles(v, w, ENDS)
    ).tolist()


def summed(grid, tops):
    """∑ₙ log p(y₁ … yₖ | θ) for each k."""
    total = 0.0
    for row in tops:
        total = total + grid.each(row)
    return total


def told(grid, total, levels):
    """What one posterior says."""
    w = grid.weights(total)
    return dict(
        {k: three(grid.cells[k], w) for k in NAMES},
        level=three(levels, w),
        typical=three(level(2, *(grid.cells[k] for k in NAMES)), w),
    ), w


def by_blocks(days):
    """A GEV for the maxima of blocks of four lengths, by maximum likelihood, and what it says about a year if all its blocks are alike."""
    out = {}
    for name, freq in CONFIG["blocks"].items():
        y, many = (
            temporal_block_maxima(days, freq).dropna("time").values,
            CONFIG["blocks_a_year"][name],
        )
        c, place, width = genextreme.fit(
            y, 0.2, loc=y.mean(), scale=y.std()
        )  # SciPy's c is −ξ
        out[name] = dict(
            count=len(y),
            mean=float(y.mean()),
            best=[float(place), float(width), float(-c)],
            level=float(
                genextreme.isf(-np.expm1(np.log1p(-1 / T) / many), c, place, width)
            ),
            typical=float(genextreme.ppf(0.5 ** (1 / many), c, place, width)),
            low=int(np.floor(y.min())),
            bars=np.bincount(np.floor(y).astype(int) - int(np.floor(y.min()))).tolist(),
        )
    return out


def by_seasons(days, rng):
    """A GEV for each season, with return levels, and the four put together to a year."""
    found = temporal_block_maxima(
        days, "QS-DEC", min_periods=CONFIG["days_at_least"], keep_time=True
    )
    out, inside, ys = {}, 1.0, np.linspace(*CONFIG["averaged_over"])
    for month, name in SEASONS.items():
        mine = found[found.time.dt.month == month].dropna("time")
        grid = on_grid(CONFIG["season_grids"][name], CONFIG["season_prior"])
        total = summed(grid, mine.values)
        cells = [grid.cells[k] for k in NAMES]
        out[name], w = told(grid, total[0], level(T, *cells))
        some = np.array(cells)[:, rng.choice(len(w), CONFIG["draws"], p=w)]
        inside = inside * np.asarray(gev_cdf(ys[:, None], *map(jnp.asarray, some)))
        out[name] |= dict(
            # a winter has the year of its January
            years=(mine.time.dt.year.values + (month == 12)).tolist(),
            maxima=mine.values.tolist(),
            days=[str(d)[:10] for d in mine.time_of_max.values],
            curve=[three(level(t, *some)) for t in CURVE],
        )
    at = [float(np.interp(1 - 1 / T, inside[:, i], ys)) for i in range(inside.shape[1])]
    return dict(out, together=three(at))


def gaps(days, tops, rng):
    """How much lower the yearly maximum comes out when days are lost, one by one or in a row."""
    values, when = days.values, days.time.dt.dayofyear.values
    year = days.time.dt.year.values - int(days.time.dt.year[0])

    def lower(lost):
        left = np.full(len(tops), -np.inf)
        np.maximum.at(left, year[~lost], values[~lost])
        return tops - left

    def told_of(make):
        off = np.array([lower(make()) for _ in range(CONFIG["gaps"]["repeats"])])
        return [float(off.mean()), float((off > 0).mean())]

    first, last = CONFIG["gaps"]["hot"]

    def hole(n):  # one a year, anywhere in the hot season
        start = rng.integers(first, last - n + 2, len(tops))[year]
        return (when >= start) & (when < start + n)

    month = days.time.dt.month.values
    without = {m: lower(month == m) for m in CONFIG["gaps"]["months"]}
    hot_days = (when >= first) & (when <= last)
    return dict(
        months={
            str(m): [float(off.mean()), float(off.max()), float((off > 0).mean())]
            for m, off in without.items()
        },
        fewest=[
            int(np.bincount(year).min()),
            int(np.bincount(year[hot_days]).min()),
        ],  # days that a year has, and its hot season
        shares=[
            [s, *told_of(lambda s=s: rng.random(len(values)) < s)]
            for s in CONFIG["gaps"]["shares"]
        ],
        lengths=[[n, *told_of(lambda n=n: hole(n))] for n in CONFIG["gaps"]["lengths"]],
    )


if __name__ == "__main__":
    days, rng = load(), np.random.default_rng(CONFIG["seed"])
    kept = {"days": largest(days), "spells": largest(spells(days))}
    top = kept["days"].values[:, 0]
    if not np.array_equal(top, kept["spells"].values[:, 0]):
        raise ValueError("the hottest day of a year has to be the peak of a spell")
    years = kept["days"].time.dt.year.values
    first, last = pd.Timestamp(f"{years[0]}-01-01"), pd.Timestamp(f"{years[-1]}-12-31")
    out = dict(
        first=int(years[0]),
        last=int(years[-1]),
        size=days.size,
        missing=int((last - first).days + 1 - days.size),
        blocks=by_blocks(days),
        seasons=by_seasons(days, rng),
        seen=float(np.median(top)),
    )
    summer = out["seasons"]["summer"]
    of_summer = dict(zip(summer["years"], summer["maxima"], strict=True))
    out["not_in_summer"] = [
        [int(y), of_summer[y], float(v), str(d)[:10]]
        for y, v, d in zip(
            years, top, kept["days"].time_of_max.values[:, 0], strict=True
        )
        if of_summer.get(y) != v
    ]

    # how the largest days of a year hang together
    order = kept["days"].time_of_max.values.astype("datetime64[D]").astype(int)
    out["neighbours"] = float((np.abs(order[:, 0] - order[:, 1]) == 1).mean())
    out["in_spells"] = {
        str(r): float(
            np.mean(
                [1 + (np.diff(np.sort(o[:r])) >= KEPT["apart"]).sum() for o in order]
            )
        )
        for r in range(1, order.shape[1] + 1)
    }

    # the same law, given one to ten values of each year
    grid = on_grid(CONFIG["grid"])
    cells = [grid.cells[k] for k in NAMES]
    levels, curve = level(T, *cells), [level(t, *cells) for t in CURVE]
    out["periods"] = CURVE.tolist()
    for name, found in kept.items():
        halves = [
            summed(grid, found.values[part])
            for part in (years <= CONFIG["halves"], years > CONFIG["halves"])
        ]
        total = halves[0] + halves[1]
        rows = []
        for r in range(KEPT["most"]):
            says, w = told(grid, total[r], levels)
            says["curve"] = [three(c, w) for c in curve]
            if r + 1 in (1, CONFIG["shown"]):
                says["levels"] = {
                    str(t): three(level(t, *cells), w) for t in CONFIG["periods"]
                }
                says["halves"] = [
                    told(grid, half[r], levels)[0]["level"] for half in halves
                ]
            rows.append(says)
        out[name] = dict(
            values=found.values.tolist(),
            at=[[str(d)[:10] for d in row] for row in found.time_of_max.values],
            average=found.values.mean(0).tolist(),
            fits=rows,
        )
    out["apart"] = {
        str(k): told(
            grid,
            summed(grid, largest(spells(days, k), CONFIG["shown"]).values)[-1],
            levels,
        )[0]["level"]
        for k in CONFIG["apart_tried"]
    }
    out["gaps"] = gaps(days, top, rng)
    (HERE / "fits/fit.json").write_text(json.dumps(out, indent=1))

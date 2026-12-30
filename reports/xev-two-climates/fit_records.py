"""Tutorial 9.3: how often a record should fall. Seville's hottest day of each year, every date of its calendar, and the cells of Iberia. Writes `fits/records.json`."""

import json

import jax
import numpy as np
import pandas as pd
from climates import HERE
from laws import ENDS, chance, posterior, three
from maps import YEARS, by_month, heat, hottest, warming
from scipy.stats import genextreme

from geobench.tutorials.settings import read_settings
from geobench.tutorials.years import by_date


CONFIG = read_settings(__file__)
PRIOR = read_settings(HERE.parent / "xev-iberia-drivers/fit_warming.py")["prior"]
FIRST, LAST = CONFIG["years"]
SPAN = np.arange(FIRST, LAST + 1)
RANK = 1 / np.arange(
    1, len(SPAN) + 1
)  # the chance of a record in the year k, if the climate stands still


def fell(y):
    """Whether each value of a column beats all before it: (year, …). The first year is one. A NaN never is."""
    y = np.where(np.isnan(y), -np.inf, y)
    best = np.maximum.accumulate(y, 0)
    return np.concatenate([np.isfinite(y[:1]), y[1:] > best[:-1]])


def margins(y):
    """By how much each record beats the one before; NaN where there is none, and in the first year."""
    best = np.maximum.accumulate(np.where(np.isnan(y), -np.inf, y), 0)
    out = np.full(y.shape, np.nan)
    before = np.where(np.isfinite(best[:-1]), best[:-1], np.nan)
    step = best[1:] - before
    out[1:] = np.where(fell(y)[1:], step, np.nan)
    return out


def seville():
    """The highest temperature of each day, as (year, date) with NaN for a day that is missing."""
    days = pd.read_csv(
        HERE.parent / "xev-seville-hottest-day/data/noaa.csv",
        index_col="day",
        parse_dates=True,
    ).highest
    days = days[(days.index.year >= FIRST) & (days.index.year <= LAST)]
    table = by_date(days.to_numpy(), days.index, FIRST, len(SPAN))
    known = by_date(np.ones(len(days)), days.index, FIRST, len(SPAN))
    return np.where(known > 0, table, np.nan)


def many_records(chances):
    """The chance of n records, n = 0, 1, …, when each year has its own chance and they don't know of each other."""
    law = np.ones(1)
    for p in chances:
        law = np.convolve(law, [1 - p, p])
    return law


def of_years(y, x):
    """The hottest day of each year: its records, how many there should be, and what a trend changes."""
    rng = np.random.default_rng(CONFIG["seed"])
    still = many_records(RANK)
    v, worth = posterior(jax.random.PRNGKey(CONFIG["seed"]), y, x[:, None], prior=PRIOR)
    v = np.asarray(v)
    start, slope, spread, shape = np.median(v, 0)
    scale = np.exp(spread)
    n = len(y)

    def made(slope):
        return genextreme.rvs(
            -shape,
            loc=start + slope * x,
            scale=scale,
            size=(CONFIG["made"], n),
            random_state=rng,
        )

    moving, standing = made(slope), made(0.0)
    count = lambda z: fell(z.T).sum(0)
    # the smallest number of records that a still climate reaches less often than the level
    over = np.cumsum(still[::-1])[::-1]
    enough = int(np.argmax(over < CONFIG["level"]))
    time = x - x.mean()
    line = lambda z: (z @ time) / (time @ time)
    # as strict as the count is
    bar = float(np.quantile(line(standing), 1 - over[enough]))
    top = y.max()
    p = chance(top, v, x[-1:])
    # the same record in a law without a trend: every year has the same globe
    flat, few = posterior(
        jax.random.PRNGKey(CONFIG["seed"]), y, 0 * x[:, None], prior=PRIOR
    )
    q = chance(top, np.asarray(flat), [0.0])
    drift = float((slope * (x[-1] - x[0]) / (n - 1)) / scale)
    # the same drift in every year, for the law with its own shape: Gumbel's formula has none
    long = np.arange(CONFIG["long"])
    steady = genextreme.rvs(
        -shape,
        loc=drift * long,
        size=(CONFIG["made"] // 2, len(long)),
        random_state=rng,
    )
    steady = fell(steady.T).mean(1)
    around = CONFIG["around"]
    return dict(
        maxima=y.tolist(),
        shape=three(v[:, 3]),
        bounded=dict(
            now=float(steady[n - 1 - around : n + around].mean()),
            end=float(steady[-CONFIG["last"] :].mean()),
            globe=float(fell(moving.T)[-1].mean()),
        ),
        fell=[int(t) for t in SPAN[fell(y)]],
        many=int(fell(y).sum()),
        should=float(RANK.sum()),
        spread=float(np.sqrt((RANK * (1 - RANK)).sum())),
        still=still[:16].tolist(),
        moving=np.bincount(count(moving), minlength=16)[:16].astype(float).tolist(),
        mean_moving=float(count(moving).mean()),
        at_most=float(still[: int(fell(y).sum()) + 1].sum()),
        enough=enough,
        false_alarm=float(over[enough]),
        seen_by_records=float((count(moving) >= enough).mean()),
        seen_by_line=float((line(moving) > bar).mean()),
        slope=three(v[:, 1]),
        worth=float(min(worth, few)),
        drift=drift,
        next=three(p),
        next_still=three(q),
        soon=three(1 - (1 - p) ** CONFIG["ahead"]),
        soon_still=three(1 - (1 - q) ** CONFIG["ahead"]),
    )


def calendar(table):
    """The records of every date, hot and cold, against orders of the years drawn at random, which keep the weather of a year together."""
    dates = np.delete(table, CONFIG["leap"], axis=1)
    rng = np.random.default_rng(CONFIG["seed"])
    sides = dict(hot=dates, cold=-dates)
    out = {k: dict(by_year=fell(z).sum(1).tolist()) for k, z in sides.items()}
    size = {k: margins(z) for k, z in sides.items()}
    pieces = [slice(a - FIRST, b - FIRST + 1) for a, b in CONFIG["pieces"]]
    drawn = {k: ([], []) for k in sides}
    for _ in range(CONFIG["shuffled"]):
        order = rng.permutation(len(dates))
        for k, z in sides.items():
            m = margins(z[order])
            drawn[k][0].append([np.isfinite(m[p]).sum() for p in pieces])
            drawn[k][1].append(
                [np.nansum(m[p]) / max(np.isfinite(m[p]).sum(), 1) for p in pieces]
            )
    for k, z in sides.items():
        out[k] |= dict(
            pieces=[int(fell(z)[p].sum()) for p in pieces],
            still=np.quantile(drawn[k][0], ENDS, axis=0).T.tolist(),
            still_mean=np.mean(drawn[k][0], 0).tolist(),
            margin=[float(np.nanmean(size[k][p])) for p in pieces],
            margin_still=np.quantile(drawn[k][1], ENDS, axis=0).T.tolist(),
            when=[[int(i), int(j)] for i, j in np.argwhere(fell(z)) if i > 0],
            equal=int(
                (
                    z[1:] == np.maximum.accumulate(np.nan_to_num(z, nan=-99), 0)[:-1]
                ).sum()
            ),
        )
    out["should"] = [float(dates.shape[1] * RANK[p].sum()) for p in pieces]
    ratio = np.array(drawn["hot"][0]) / np.maximum(drawn["cold"][0], 1)
    out["ratio_still"] = np.quantile(ratio, ENDS, axis=0).T.tolist()
    return out


def to_come(best, weather, now):
    """The chance of a record in each year to come: the value of a year is its mean `now` plus one of the `weather`, drawn at random. The record grows as it falls, so follow the law of the best so far on the grid of all that can come."""
    weather = np.sort(weather)
    grid = np.unique(np.concatenate([weather + m for m in now]))
    grid = np.r_[best, grid[grid > best]]
    law = np.zeros(len(grid))
    law[0] = 1.0
    out = np.zeros(len(now))
    for t, m in enumerate(now):
        # add the mean to the weather, as in the grid, so that equal values stay equal
        under = np.searchsorted(weather + m, grid, side="right") / len(weather)
        out[t] = (law * (1 - under)).sum()
        # the best after this year is at most g if both it and the new value are
        law = np.diff(np.r_[0.0, np.cumsum(law) * under])
    return out


def foreseen(table, x):
    """In the years before the split: a line of each date's temperature on the globe, and its weather. Then how many records it says will fall later."""
    dates = np.delete(table, CONFIG["leap"], axis=1)
    early = CONFIG["split"] > SPAN
    n, k = dates.shape[1], CONFIG["window"]
    around = (np.arange(n)[:, None] + np.arange(-k, k + 1)) % n
    first, warm = dates[early], x[early] - x[early].mean()
    mean = np.nanmean(first, 0)
    each = np.nansum((first - mean) * warm[:, None], 0) / (warm**2).sum()
    out = {}
    late = x - x.mean()
    known = np.nansum((dates - np.nanmean(dates, 0)) * late[:, None], 0)
    known = known / (late**2).sum()
    # the last one is a line that nobody had in the year of the split
    for name, slope in (
        ("moving", each[around].mean(1)),
        ("still", np.zeros(n)),
        ("hindsight", known[around].mean(1)),
    ):
        # the mean and the line of a date come from the dates around it, so that it doesn't chase its own weather
        middle = mean[around].mean(1)
        away = first - middle - slope * warm[:, None]
        for side, sign in (("hot", 1), ("cold", -1)):
            best = np.nanmax(sign * first, 0)
            total = np.zeros((~early).sum())
            for d in range(n):
                weather = (sign * away[:, around[d]]).ravel()
                now = middle[d] + slope[d] * (x[~early] - x[early].mean())
                total += to_come(best[d], weather[np.isfinite(weather)], sign * now)
            out[f"{side}_{name}"] = total.tolist()
    out["came"] = {
        side: float(fell(sign * dates)[~early].sum())
        for side, sign in (("hot", 1), ("cold", -1))
    }
    out["slope"] = [float(each.mean()), float(known.mean())]
    return out


def of_cells(tops):
    """When each cell of Iberia had its hottest day, against orders of the years drawn at random, the same for all cells."""
    rng = np.random.default_rng(CONFIG["seed"])
    late = np.array(CONFIG["late"])
    share = lambda z: (YEARS[z.argmax(0)][None] >= late[:, None]).mean(1)
    drawn = [
        [*share(z), fell(z).sum(0).mean()]
        for z in (tops[rng.permutation(len(tops))] for _ in range(CONFIG["shuffled"]))
    ]
    return dict(
        year=YEARS[tops.argmax(0)].tolist(),
        many=fell(tops).sum(0).tolist(),
        mean=float(fell(tops).sum(0).mean()),
        should=float((1 / np.arange(1, len(tops) + 1)).sum()),
        late={
            str(t): dict(share=float(s), years=int(YEARS[-1] - t + 1))
            for t, s in zip(late, share(tops), strict=True)
        },
        still=np.quantile(drawn, ENDS, axis=0).T.tolist(),
        still_mean=np.mean(drawn, 0).tolist(),
    )


def globe():
    """The records of the globe's own mean temperature since it warms steadily, against the formula for a drift."""
    table = by_month("globe").anomaly
    yearly = table.groupby(table.index.year).agg(["mean", "size"])
    yearly = yearly["mean"][yearly["size"] == 12]
    late = yearly.loc[CONFIG["steady"] :]
    t = np.arange(len(late))
    slope, start = np.polyfit(t, late.to_numpy(), 1)
    left = late.to_numpy() - start - slope * t
    # the scale of a Gumbel with this standard deviation
    scale = left.std(ddof=2) * np.sqrt(6) / np.pi
    beaten = fell(yearly.to_numpy())
    return dict(
        first=int(yearly.index[0]),
        still=float(
            (1 / np.arange(len(yearly) - len(late) + 1, len(yearly) + 1)).sum()
        ),
        slope=float(slope),
        scale=float(scale),
        drift=float(slope / scale),
        came=int(beaten[-len(late) :].sum()),
        years=len(late),
        foreseen=float(len(late) * drifting(slope / scale)),
        fell=[int(y) for y in late.index[beaten[-len(late) :]]],
    )


def drifting(drift, t=None):
    """The chance of a record in the year t of a Gumbel law whose location drifts, in units of its scale a year; after a very long time without `t`."""
    return -np.expm1(-drift) / (1.0 if t is None else -np.expm1(-drift * t))


if __name__ == "__main__":
    table = seville()
    x = warming()[np.isin(YEARS, SPAN)]
    n = len(SPAN)
    out = dict(
        years=of_years(np.nanmax(table, 1), x),
        calendar=calendar(table),
        foreseen=foreseen(table, x),
        cells=of_cells(hottest(*heat())),
        globe=globe(),
        missing=int(np.isnan(np.delete(table, CONFIG["leap"], 1)).sum()),
    )
    if out["years"]["worth"] < CONFIG["least"]:
        raise RuntimeError("the draws are worth too few")
    (HERE / "fits/records.json").write_text(json.dumps(out, indent=1))
    skip = ("maxima", "when", "year", "many_by", "by_year")
    for k, r in out.items():
        print(
            k,
            {
                a: (
                    {c: d for c, d in b.items() if c not in skip}
                    if isinstance(b, dict)
                    else b
                )
                for a, b in r.items()
                if a not in skip
            }
            if isinstance(r, dict)
            else r,
        )

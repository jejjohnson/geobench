"""How many events there are among the days above a line, in the rain and the nights of València, and what follows from them. Writes `fits/fit.json`."""

import json

import numpy as np
import pandas as pd
from pyrox_xtreme.extraction import (
    decluster_runs,
    decluster_separation,
    estimate_extremal_index,
)
from storms import CONFIG as SHARED
from storms import HERE, level, line_of, posterior, read

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
YEARS = SHARED["years"][1] - SHARED["years"][0] + 1


def named(days, i):
    return [str(days.time.values[i])[:10], float(days.values[i])]


def clusters(days, u, r):
    """The places of the days of each event, by runs. The library gives the last day of each: the others are those since the one before."""
    above = np.flatnonzero(days.values > u)
    last = np.flatnonzero(decluster_runs(days, u, min_separation=r).notnull())
    return np.split(above, np.searchsorted(above, last[:-1], side="right"))


def chance_of_gaps(days, u, rng):
    """How many times two days above the line are 1, 2, … days apart, and how often chance alone would do it: the years near each other swap their 1st of January, then their 2nd, and so on, so that the season and the slow changes stay and the weather goes."""
    when = pd.DatetimeIndex(days.time.values)
    year = when.year.to_numpy() - SHARED["years"][0]
    # 366 places a year: 29 February has its own
    date = (pd.to_datetime("2024-" + when.strftime("%m-%d")).dayofyear - 1).to_numpy()
    table = np.zeros((YEARS, 366), bool)
    table[year, date] = days.values > u
    longest, group = CONFIG["longest_gap"], CONFIG["together"]

    def count(t):
        apart = np.diff(np.flatnonzero(t.ravel()))
        return np.bincount(np.minimum(apart, longest + 1), minlength=longest + 2)[1:-1]

    many = []
    for _ in range(CONFIG["shuffles"]):
        order = rng.random((YEARS, 366)).argsort(0, kind="stable")
        for g in range(0, YEARS, group):
            order[g : g + group] = g + rng.random((group, 366)).argsort(0)
        many.append(count(np.take_along_axis(table, order, 0)))
    return dict(
        seen=count(table).tolist(),
        chance=np.mean(many, 0).tolist(),
        high=np.quantile(many, CONFIG["below"], 0).tolist(),
    )


def told(name):
    """The counts of one record."""
    raw = read(name)
    days, u = raw.fillna(0.0), line_of(raw)
    above = days.values > u
    late = days.time.dt.year.values >= CONFIG["halves"]
    every = range(1, max(CONFIG["quiet"]) + 1)
    out = dict(
        line=u,
        days=int(above.sum()),
        late=int((above & late).sum()),
        missing=int(raw.isnull().sum()),
        # for 1, 2, … days between two events
        runs=[int(decluster_runs(days, u, min_separation=r).count()) for r in every],
        peaks=[decluster_separation(days, u, d).size for d in every],
        # a peak next to a missing day, when nobody fills the gap
        lost=[
            named(raw, i)
            for i in np.flatnonzero(
                raw.time.isin(decluster_separation(days, u, 1).time)
                & ~raw.time.isin(decluster_separation(raw, u, 1).time)
            )
        ],
        index={
            str(r): estimate_extremal_index(days, u, min_separation=r)
            for r in CONFIG["quiet"]
        },
        sizes={},
        longest={},
        not_the_last={},
        gaps=chance_of_gaps(days, u, np.random.default_rng(CONFIG["seed"])),
    )
    for r in CONFIG["quiet"]:
        found = clusters(days, u, r)
        out["sizes"][str(r)] = np.bincount([len(c) for c in found])[1:].tolist()
        big = max(found, key=len)
        out["longest"][str(r)] = [named(days, big[0]), named(days, big[-1]), len(big)]
        out["not_the_last"][str(r)] = sum(
            int(days.values[c].argmax() != len(c) - 1) for c in found
        )
    return out


def totals(days, u):
    """The largest storms by their wettest day, and by everything that fell on their days above the line."""
    out = {}
    for how in ("max", "sum"):
        kept = decluster_runs(
            days, u, reduction=how, min_separation=CONFIG["storm"]
        ).dropna("time")
        order = np.argsort(-kept.values)[:6]
        out[how] = [named(kept, i) for i in order]
    return out


def levels(days, u):
    """The storm of 100 years, by what counts as an event."""
    grid = posterior(CONFIG)

    def over(kept):
        x = kept.values
        return x[x > u] - u

    ways = {"all days": over(days)}
    for r in CONFIG["compared"]:
        ways[f"runs {r}"] = over(decluster_runs(days, u, min_separation=r))
        ways[f"peaks {r}"] = over(decluster_separation(days, u, r))
    ways["totals"] = over(
        decluster_runs(days, u, reduction="sum", min_separation=CONFIG["storm"])
    )
    return {k: level(v, u, YEARS, grid) for k, v in ways.items()}


if __name__ == "__main__":
    rain = read("rain").fillna(0.0)
    u = line_of(read("rain"))
    out = {name: told(name) for name in ("rain", "nights")}
    out |= dict(totals=totals(rain, u), levels=levels(rain, u))
    (HERE / "fits/fit.json").write_text(json.dumps(out, indent=1))

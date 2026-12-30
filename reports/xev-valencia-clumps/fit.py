"""How much the days above a line clump in the rain and the nights of València, and how much of that is weather, season and climate. Writes `fits/fit.json`."""

import json

import numpy as np
from clumps import CONFIG as SHARED
from clumps import HERE, by_runs, every_way, ranges, read

from geobench.tutorials.settings import read_settings
from geobench.tutorials.years import by_date, day_after_day, shuffle_years


CONFIG = read_settings(__file__)
FIRST, LAST = SHARED["years"]
YEARS = LAST - FIRST + 1


def forgetful(above, rng):
    """θ of the same record without its weather, on average."""
    table = by_date(above.to_numpy(), above.index, FIRST, YEARS)
    made = [
        every_way(day_after_day(shuffle_years(table, CONFIG["together"], rng), FIRST))
        for _ in range(CONFIG["shuffles"])
    ]
    return {k: float(np.mean([m[k] for m in made])) for k in made[0]}


def whole_years(above):
    """A row for each year, its days in a row, so that the empty place of a year of 365 days is at its end."""
    table = np.zeros((YEARS, 366), bool)
    table[above.index.year - FIRST, above.index.dayofyear - 1] = above
    return table


def lines(days):
    """Three lines at the same percentile: one for all days, one for each month, and one for each month of eleven years in a row."""
    month = days.index.month
    block = (days.index.year - FIRST) // CONFIG["together"]
    groups = dict(one=0 * month, month=month, both=100 * block + month)
    return {
        k: days.groupby(g).transform(lambda v: v.quantile(SHARED["share"]))
        for k, g in groups.items()
    }


def told(name):
    """The numbers of one record."""
    days, rng = read(name), np.random.default_rng(CONFIG["seed"])
    u = days.quantile(SHARED["share"])
    above, top = days > u, days.groupby(days.index.year).max()
    many, r = int(above.sum()), CONFIG["quiet"][name]
    theta = by_runs(above, r)
    out = dict(
        line=u,
        days=many,
        theta=theta,
        clusters=round(theta * many),
        empty=int((top <= u).sum()),
        # the years without a day above the line, if days or clusters come by chance
        forget=YEARS * float(np.exp(-many / YEARS)),
        clump=YEARS * float(np.exp(-theta * many / YEARS)),
        needed=float(-np.log((top <= u).mean()) * YEARS / many),
        lines={},
        heights={},
    )
    for k, line in lines(days).items():
        over = days > line
        out["lines"][k] = dict(
            days=int(over.sum()),
            lowest=float(line.min()),
            highest=float(line.max()),
            seen=every_way(over),
            # with one line the climate clumps too, which years in a new order do not keep
            range=ranges(whole_years(over), rng, CONFIG["again"]),
            forget=forgetful(over, rng),
        )
    for share in CONFIG["shares"]:
        line = days.quantile(share)
        out["heights"][str(share)] = dict(line=line, days=int((days > line).sum())) | (
            every_way(days > line)
        )
    # how often a year stays below a value, for values from a low line up to the record
    low, points = CONFIG["grid"]
    grid = np.unique(days.quantile(np.linspace(low, 1, points)))
    out["year"] = dict(
        z=grid.tolist(),
        share=[float((days > z).sum() / days.count()) for z in grid],
        below=[float((top <= z).mean()) for z in grid],
    )
    return out


if __name__ == "__main__":
    out = {name: told(name) for name in ("rain", "nights")}
    (HERE / "fits/fit.json").write_text(json.dumps(out, indent=1))
    for name, o in out.items():
        print(name, {k: v for k, v in o.items() if not isinstance(v, dict)})
        for k, v in o["lines"].items():
            print(
                " ",
                k,
                v["days"],
                *(
                    {a: np.round(b, 2).tolist() for a, b in v[w].items()}
                    for w in ("seen", "range", "forget")
                ),
            )

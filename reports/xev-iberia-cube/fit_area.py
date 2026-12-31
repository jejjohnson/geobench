"""How much an average over an area takes from the wettest day, learned from pairs of gauges (tutorial 23.4). No reanalysis is needed for this."""

import json
from itertools import combinations

import numpy as np
from cube import HERE
from network import coastal
from scipy.optimize import least_squares
from together import YEARS, days, distances, stations

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def yearly(x, year, seen):
    """The highest value of each year, nan where a year has too many holes: (year, ...)."""
    top = np.stack([np.nanmax(np.where(seen[year == y], x[year == y], 0.0), 0) for y in YEARS])
    whole = np.stack([seen[year == y].mean(0) for y in YEARS]) >= CONFIG["whole"]
    return np.where(whole, top, np.nan)


def of_mean(x, year, some):
    """The wettest day of the mean of some gauges, over the mean of their own wettest days: in the years that all of them have, and in the wettest of these."""
    seen = np.isfinite(x[:, some]).all(1)
    own = yearly(x[:, some], year, np.repeat(seen[:, None], len(some), 1)).mean(1)
    mean = yearly(x[:, some].mean(1), year, seen)
    there = np.isfinite(mean)
    if not there.any():
        return 0, np.nan, np.nan
    own, mean = own[there], mean[there]
    top = np.argsort(own)[-max(1, len(own) // CONFIG["rare"]) :]
    return len(own), mean.mean() / own.mean(), mean[top].mean() / own[top].mean()


def alike(away, reach, power):
    """How much two gauges count as one on their wettest days: 1 at the same spot, 0 far away."""
    return np.exp(-((away / reach) ** power))


def factor(away, reach, power):
    """What the mean of places keeps of their own wettest day, from the distances between all of them, a place with itself included."""
    return np.sqrt(alike(away, reach, power).mean((-2, -1)))


def square(sides, reach, power, rng):
    """The same for all places of a rectangle, by pairs of places drawn in it."""
    a, b = rng.random((2, CONFIG["points"], 2)) * np.asarray(sides)
    return float(np.sqrt(alike(np.hypot(*(a - b).T), reach, power).mean()))


def learned(away, ratio, years):
    """Reach and power of `alike` from pairs, whose ratio is √((1 + ρ) / 2)."""
    off = lambda q: np.sqrt(years) * (np.sqrt((1 + alike(away, *np.exp(q))) / 2) - ratio)
    return np.exp(least_squares(off, CONFIG["start"], bounds=CONFIG["bounds"]).x)


if __name__ == "__main__":
    where = stations()
    when, x = days("rain")
    year, away = when.year.to_numpy(), distances(where)
    near_sea = coastal(where)
    rows = []
    for i, j in zip(*np.triu_indices(len(where), 1), strict=True):
        if away[i, j] < CONFIG["far"]:
            n, ratio, rare = of_mean(x, year, [i, j])
            if n >= CONFIG["common"]:
                rows.append((i, j, away[i, j], n, ratio, rare, near_sea[i] and near_sea[j]))
    table = np.array(rows, float)
    d, n, ratio, sea = table[:, 2], table[:, 3], table[:, 4], table[:, 6] > 0
    rng = np.random.default_rng(CONFIG["seed"])
    out = dict(
        pairs=[dict(names=[where.name.iloc[int(r[0])], where.name.iloc[int(r[1])]], away=float(r[2]), years=int(r[3]), ratio=float(r[4]), rare=float(r[5]), sea=bool(r[6])) for r in rows],
        curves={},
    )
    sides = np.linspace(*CONFIG["sides"][:2], CONFIG["sides"][2])
    curves = {}
    for name, some in (("all", sea | True), ("sea", sea), ("inland", ~sea)):
        fit = learned(d[some], ratio[some], n[some])
        # pairs share stations, so whole stations are drawn again
        ends = table[some, :2].astype(int)
        times = [np.bincount(rng.choice(np.unique(ends), len(np.unique(ends))), minlength=len(where)) for _ in range(CONFIG["redrawn"])]
        counts = [t[ends].prod(1) for t in times]
        many = [learned(d[some], ratio[some], n[some] * c) for c in counts if (c > 0).sum() >= CONFIG["least"]]
        curves[name] = fit
        cells = [square(CONFIG["cell"], *q, rng) for q in many]
        out["curves"][name] = dict(
            fit=fit.tolist(), pairs=int(some.sum()), years=int(n[some].sum()),
            off=float(np.sqrt(np.average((np.sqrt((1 + alike(d[some], *fit)) / 2) - ratio[some]) ** 2, weights=n[some]))),
            square=[square((s, s), *fit, rng) for s in sides],
            cell=[square(CONFIG["cell"], *fit, rng), *np.quantile(cells, CONFIG["ends"]).tolist()],
            usual=float(np.average(ratio[some], weights=n[some])), rare=float(np.average(table[some, 5], weights=n[some])),
        )
    out["sides"] = sides.tolist()
    # does the curve of pairs say what the mean of three gauges keeps?
    out["threes"] = []
    for some in map(list, combinations(range(len(where)), 3)):
        square_of = away[np.ix_(some, some)]
        if square_of.max() < CONFIG["round"]:
            m, seen, _ = of_mean(x, year, some)
            if m >= CONFIG["common"]:
                kind = "sea" if near_sea[some].all() else "inland"
                out["threes"].append(dict(names=where.name.iloc[some].tolist(), years=m, seen=float(seen), said=float(factor(square_of, *curves[kind]))))
    (HERE / "fits/area.json").write_text(json.dumps(out))
    print(json.dumps({k: v for k, v in out.items() if k != "pairs"}, indent=None))

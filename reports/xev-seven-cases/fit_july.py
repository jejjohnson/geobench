"""Tutorial 24.1: how rare the heat of July 2022 was in Iberia, for fifty ways to say what "the heat" is, and how much likelier the warming made it. Writes `fits/july.json` and `fits/july.npz`."""

import jax
import numpy as np
import pandas as pd
import xarray as xr
from cases import HERE, save, three
from climates import NEVER, ends, ratio
from laws import both, chance, foreseen, level, posterior, posteriors, shift
from maps import YEARS, cell_of, cells, heat, warming

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
PRIOR = read_settings(HERE.parent / "xev-iberia-drivers/fit_warming.py")["prior"]
KEY = jax.random.PRNGKey(CONFIG["seed"])
START, END = (pd.Timestamp(d) for d in CONFIG["event"])
NOW = int(np.flatnonzero(YEARS == CONFIG["year"])[0])


def areas(lat, lon):
    """The weight of each cell in the mean over each area, by the name of the area."""
    middle = cell_of(CONFIG["centre"])
    size = np.cos(np.radians(lat))
    out = {}
    for name, side in CONFIG["sides"].items():
        half = (side // 2 + 0.05) * CONFIG["cell"]
        near = np.abs(lat - lat[middle]) < half
        near &= np.abs(lon - lon[middle]) < half
        kept = size * (near if side else 1.0)
        out[name] = kept / kept.sum()
    return out


def windows(series, when, length):
    """The highest mean over `length` days in a row of each year, and the highest one inside the month of the event. (year, …), (…)"""
    summed = np.cumsum(np.concatenate([np.zeros_like(series[:1]), series]), 0)
    mean = (summed[length:] - summed[:-length]) / length
    first, last = when[: len(mean)], when[length - 1 :]
    # a window belongs to the year in which it ends
    year = last.year.to_numpy()
    top = np.array([mean[year == y].max(0) for y in YEARS])
    return top, mean[(first >= START) & (last <= END)].max(0)


def told(v, height, x, law=shift):
    """What a fit says of a height in a climate x: how rare it is, how rare without the warming, and how many degrees the warming is worth."""
    p1, p0 = (chance(height, v, [w], law) for w in (x, 0.0))
    r = ratio(p1, p0)
    if law is shift:
        warmer = v[:, 1] * x
    else:  # the height that was as rare without the warming
        warmer = height - (
            v[:, 0] + np.exp(-v[:, 3] * x) * (height - v[:, 0] - v[:, 1] * x)
        )
    return dict(
        period=ends(1 / np.maximum(p1, NEVER)),
        mean_period=float(1 / p1.mean()),
        before=ends(np.where(p0 > NEVER, 1 / np.maximum(p0, NEVER), np.inf)),
        ratio=ends(r),
        never=float((p0 <= NEVER).mean()),
        degrees=three(warmer),
    )


def fitted(y, x, seen=None, law=shift, many=CONFIG["table_draws"]):
    seen = np.ones(len(y)) if seen is None else np.asarray(seen, float)
    v, worth = posterior(KEY, y, x[:, None], seen, prior=PRIOR, law=law, many=many)
    return np.asarray(v), float(worth)


def table(series, when, x):
    """Every definition: the height of the event, its rank, and what the fit says. And how rare each year was in its own climate, for each definition. (definition, year)"""
    rows, own = [], []
    for name, one in series.items():
        for length in CONFIG["lengths"]:
            top, height = windows(one, when, length)
            v, worth = fitted(top, x)
            rows.append(
                dict(
                    area=name,
                    days=length,
                    height=float(height),
                    rank=int((top >= height - 1e-9).sum()),
                    worth=worth,
                )
                | told(v, height, x[NOW])
            )
            own.append(
                [chance(z, v, [w]).mean() for z, w in zip(top, x, strict=True)]
            )
    return rows, np.array(own)


def rarest(own, rng):
    """What it means to pick the definition with which a year looks rarest.

    A year passes the 1-in-T height of one definition with a chance q. If the definitions
    were strangers, one of N would be passed with 1 − (1 − q)^N. Here they are worth
    θ < N, as the cells of tutorial 2.2 are, and θ is read off the share of the years that
    pass at least one of them.
    """
    q, p = CONFIG["passed"], own.min(0)

    def worth(p):
        return np.log1p(-(p < q).mean(-1)) / np.log1p(-q)

    fair = lambda theta: 1 / -np.expm1(theta * np.log1p(-p))
    again = p[rng.integers(0, len(p), (CONFIG["redrawn"], len(p)))]
    ends_of = np.quantile(worth(again), CONFIG["range"])
    return dict(
        worth=[float(worth(p)), *map(float, ends_of)],
        picked=(1 / p).tolist(),
        fair=fair(worth(p)).tolist(),
        fair_now=[float(fair(w)[NOW]) for w in (worth(p), *ends_of[::-1])],
        typical=float(np.median(1 / p)),
        passed=[
            dict(period=T, years=int((p < 1 / T).sum())) for T in CONFIG["periods"]
        ],
    )


def by_day(days, when):
    """How far each cell was above its usual temperature on each day of the event. (day, cell)"""
    first, last = (pd.Timestamp(d) for d in CONFIG["days"])
    shown = (when >= first) & (when <= last)
    old = (when.year >= CONFIG["normal"][0]) & (when.year <= CONFIG["normal"][1])
    out = []
    for d in when[shown]:
        away = np.abs(when.dayofyear.to_numpy() - d.dayofyear)
        out.append(days[old & (away <= CONFIG["window"])].mean(0))
    return days[shown] - np.array(out), when[shown]


def ahead(v, height, x):
    """The same heat in warmer climates: the chance in a year, and that it comes at least once in the next years."""
    globe = np.linspace(*CONFIG["globe"][:2], CONFIG["globe"][2])
    p = [chance(height, v, [g]) for g in globe]
    steps = {}
    for g in (x[NOW], x[-1], *CONFIG["steps"]):
        q = chance(height, v, [g])
        steps[f"{g:.2f}"] = dict(
            period=ends(1 / np.maximum(q, NEVER)),
            once=three(1 - (1 - q) ** CONFIG["period"]),
        )
    return dict(globe=globe.tolist(), chance=[three(q) for q in p], steps=steps)


def second_record(x):
    """The same definition in ERA5, whose heat is that of a model."""
    with xr.open_dataset(
        HERE.parent / "xev-iberia-cube/data/cube.nc", engine="h5netcdf"
    ) as maps:
        size = np.cos(np.radians(maps.latitude)) * maps.iberia
        series = maps.highest.weighted(size).mean(("latitude", "longitude")).values
        when = pd.DatetimeIndex(maps.time.values)
    top, height = windows(series, when, CONFIG["chosen"][1])
    v, worth = fitted(top, x)
    return dict(
        height=float(height),
        rank=int((top >= height - 1e-9).sum()),
        worth=worth,
        slope=three(v[:, 1]),
        top=top.tolist(),
    ) | told(v, height, x[NOW])


if __name__ == "__main__":
    rng = np.random.default_rng(CONFIG["seed"])
    days, when = heat()
    lat, lon = cells()
    x = warming()
    weights = areas(lat, lon)
    series = {k: days @ w for k, w in weights.items()}
    rows, own = table(series, when, x)

    area, length = CONFIG["chosen"]
    top, height = windows(series[area], when, length)
    v, worth = fitted(top, x, many=CONFIG["draws"])
    w, both_worth = fitted(top, x, law=both, many=CONFIG["draws"])
    seen = CONFIG["split"] >= YEARS
    u, early_worth = fitted(top, x, seen, many=CONFIG["draws"])
    still, still_worth = fitted(top, np.zeros_like(x), many=CONFIG["draws"])
    n_later = int((~seen).sum())
    p_later = np.array(
        [chance(height, u, [g]).mean() for g in x[~seen]]
    )

    # every cell by itself, with the same length
    tops, heights = windows(days, when, length)
    many = days.shape[1]
    wide = np.broadcast_to(x[:, None], (many, len(YEARS), 1))
    each, each_worth = posteriors(
        jax.random.split(KEY, many),
        tops.T,
        wide,
        np.ones((many, len(YEARS))),
        prior=PRIOR,
        many=CONFIG["map_draws"],
    )
    each = np.asarray(each)
    p = np.array([chance(z, q, x[NOW : NOW + 1]) for z, q in zip(heights, each, strict=True)])
    away, shown = by_day(days, when)

    save(
        "july",
        years=YEARS.tolist(),
        warming=x.tolist(),
        table=rows,
        rarest=rarest(own, rng),
        chosen=dict(
            top=top.tolist(),
            height=float(height),
            worth=worth,
            level=three(v[:, 0]),
            slope=three(v[:, 1]),
            scale=three(np.exp(v[:, 2])),
            shape=three(v[:, 3]),
            hundred={
                f"{g:.2f}": three(level(CONFIG["rare"], v, [g])) for g in (0.0, x[NOW], x[-1])
            },
            line=[three(v[:, 0] + v[:, 1] * g) for g in x],
        )
        | told(v, height, x[NOW]),
        both=dict(worth=both_worth) | told(w, height, x[NOW], both),
        early=dict(
            worth=early_worth,
            later=n_later,
            due=float(p_later.sum()),
            came=int((top[~seen] >= height - 1e-9).sum()),
        )
        | told(u, height, x[NOW]),
        still=dict(
            worth=still_worth, period=ends(1 / chance(height, still, [0.0]))
        ),
        gain=float((foreseen(v, top, x[:, None]) - foreseen(still, top, 0 * x[:, None])).sum()),
        ahead=ahead(v, height, x),
        second=second_record(x),
        cells=dict(
            least_worth=float(np.min(each_worth)),
            first=int((tops >= heights - 1e-9).sum(0).tolist().count(1)),
            many=many,
            often=float((np.median(1 / np.maximum(p, NEVER), 1) < 10).mean()),
            rare=float((np.median(1 / np.maximum(p, NEVER), 1) > 100).mean()),
        ),
        days=[str(d.date()) for d in shown],
        daily=(away @ weights[area]).tolist(),
    )
    np.savez_compressed(
        HERE / "fits/july.npz",
        away=np.round(away * 10).astype("i2"),
        height=heights.astype("f4"),
        period=np.median(1 / np.maximum(p, NEVER), 1).astype("f4"),
        rank=(tops >= heights - 1e-9).sum(0).astype("i2"),
        series=series[area].astype("f4"),
    )

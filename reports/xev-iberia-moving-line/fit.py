"""Lines that move with the year, the season or the warmth, for the summers of Seville and all cells of Iberia. Writes `fits/fit.json` and `fits/slopes.npz`."""

import json

import numpy as np
import xarray as xr
from line import (
    CONFIG as SHARED,
)
from line import (
    ENDS,
    HERE,
    constant,
    drawn_again,
    events,
    grid_of,
    moving_line,
    nearest,
    rare,
    read,
    summers,
    warmth,
    with_line,
)
from pyrox_xtreme.extraction import quantile_threshold
from pyrox_xtreme.extraction.quantile_regression import (
    XarrayQuantileRegressor,
    quantile_regression_threshold,
)

from geobench.tutorials.runs import run_jobs
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
SHARE = SHARED["share"]


def slopes(year, rows, share):
    """°C in ten years, for each cell. rows: (year, day, cell)"""
    x = np.repeat(year, rows.shape[1])
    cells = rows.reshape(len(x), -1).T
    return dict(each=[10 * moving_line(x, y, share)[1] for y in cells])


def again(year, rows, share, whole, seed):
    """The slopes and today's lines of some records whose summers, or whose days, are drawn again."""
    rng, out = np.random.default_rng(seed), []
    n, days = rows.shape
    for _ in range(CONFIG["again"] // 4):
        if whole:
            a, b = drawn_again(year, rows, share, rng)
        else:
            k = rng.integers(0, n * days, n * days)
            a, b = moving_line(np.repeat(year, days)[k], rows.ravel()[k], share)
        out.append([10 * b, a + b * year[-1]])
    return dict(each=out)


def together(parts):
    """What the jobs found, in one array."""
    return np.concatenate([p["each"] for p in parts])


def maps_again(year, rows, seed):
    """The mean slope of the line and of the middle over some cells, for records whose summers are drawn again, the same for every cell."""
    rng, out = np.random.default_rng(seed), []
    for _ in range(CONFIG["maps"] // CONFIG["cores"]):
        i = rng.integers(0, len(year), len(year))
        out.append(
            [
                np.mean(slopes(year[i], rows[i], s)["each"])
                for s in (SHARE, SHARED["middle"])
            ]
        )
    return dict(each=out)


def whole_year(days, warm, form):
    """Which days of the whole year are above a line that knows some things. The library solves it."""
    if form == "constant":
        line = quantile_threshold(days, SHARE)
    elif form == "year":
        line = quantile_regression_threshold(days, SHARE, "time")
    else:
        date = 2 * np.pi * days.time.dt.dayofyear.values / 365.25
        columns = [
            f(k * date) for k in range(1, CONFIG["waves"] + 1) for f in (np.cos, np.sin)
        ]
        columns.append(warm.sel(year=days.time.dt.year.values).values)
        x = xr.DataArray(
            np.column_stack(columns), coords={"time": days.time}, dims=("time", "f")
        )
        line = XarrayQuantileRegressor(quantile=SHARE).fit(x, days).predict(x)
    above = (days > line).values
    return dict(
        share=float(above.mean()),
        months=np.bincount(days.time.dt.month.values[above], minlength=13)[1:].tolist(),
    )


def told(line, rows, year, grid):
    """What a line for the summers of Seville says. line: a value for each year"""
    excess = rows - line[:, None]
    above = excess > 0
    peaks = events(excess)
    decade = year // 10 * 10
    return dict(
        line=line.tolist(),
        days=int(above.sum()),
        # days above the line in a summer, for each decade
        a_year={
            int(d): float(above[decade == d].sum(1).mean()) for d in np.unique(decade)
        },
        yearly=above.sum(1).tolist(),
        loss=float(np.where(above, SHARE * excess, (SHARE - 1) * excess).mean()),
        over=rare(peaks, len(year), grid),
    )


if __name__ == "__main__":
    maps = read()
    warm = warmth(maps)
    everywhere = summers(maps)
    cell = nearest(maps, SHARED["place"])
    rows = everywhere[..., cell]
    year = np.unique(maps.time.dt.year).astype(float)
    x, y = np.repeat(year, rows.shape[1]), rows.ravel()
    w = warm.values
    grid = grid_of(CONFIG)

    a, b = moving_line(x, y, SHARE)
    c, d = moving_line(np.repeat(w, rows.shape[1]), y, SHARE)
    lines = dict(
        constant=np.full(len(year), constant(y, SHARE)),
        year=a + b * year,
        warmth=c + d * w,
    )
    some = everywhere[..., :: CONFIG["every"]]
    seeds = np.random.SeedSequence(CONFIG["seed"]).generate_state(100).tolist()
    parts = [
        (year, rows, s, whole)
        for s in (SHARE, SHARED["middle"])
        for whole in (True, False)
    ]
    days = maps[:, cell].astype(float)
    forms = ("constant", "year", "season")
    yearly = run_jobs(
        whole_year, [(days, warm, f) for f in forms], cores=CONFIG["cores"]
    )
    drawn = run_jobs(
        again,
        [(*p, seeds.pop()) for p in parts for _ in range(4)],
        cores=CONFIG["cores"],
    )
    both = together(
        run_jobs(
            maps_again,
            [(year, some, seeds.pop()) for _ in range(CONFIG["cores"])],
            cores=CONFIG["cores"],
        )
    )
    names = ["line, summers", "line, days", "middle, summers", "middle, days"]
    each = {
        s: together(
            run_jobs(
                slopes,
                [(year, part, s) for part in np.array_split(everywhere, 8, axis=2)],
                cores=CONFIG["cores"],
            )
        )
        for s in (SHARE, SHARED["middle"])
    }
    at = {k: told(v, rows, year, grid) for k, v in lines.items()}
    out = dict(
        years=[int(year[0]), int(year[-1])],
        cell=[float(maps.latitude[cell]), float(maps.longitude[cell])],
        days_a_summer=rows.shape[1],
        warmth=w.tolist(),
        rise=float(w[-1] - w[0]),
        slope=dict(
            line=10 * b, middle=10 * moving_line(x, y, SHARED["middle"])[1], warmth=d
        ),
        slope_range={
            k: np.quantile(together(drawn[4 * i : 4 * i + 4])[:, 0], ENDS[1:]).tolist()
            for i, k in enumerate(names)
        },
        lines=at,
        # the 100-year level of today by the year's line, whose guess counts too
        today=with_line(
            [lines["year"][-1] + v for v in at["year"]["over"]["level"]],
            together(drawn[:4])[:, 1],
        ),
        whole_year=dict(zip(forms, yearly, strict=True)),
        iberia=dict(
            line=float(each[SHARE].mean()),
            middle=float(each[SHARED["middle"]].mean()),
            line_range=np.quantile(both[:, 0], ENDS[1:]).tolist(),
            middle_range=np.quantile(both[:, 1], ENDS[1:]).tolist(),
            more_range=np.quantile(both[:, 0] - both[:, 1], ENDS[1:]).tolist(),
            falling=int((each[SHARE] <= 0).sum()),
            faster=int((each[SHARE] > each[SHARED["middle"]]).sum()),
            cells=len(each[SHARE]),
            least=float(each[SHARE].min()),
            most=float(each[SHARE].max()),
        ),
    )
    (HERE / "fits/fit.json").write_text(json.dumps(out, indent=1))
    np.savez_compressed(
        HERE / "fits/slopes.npz",
        line=each[SHARE],
        middle=each[SHARED["middle"]],
        latitude=maps.latitude.values,
        longitude=maps.longitude.values,
        summers=rows,
    )

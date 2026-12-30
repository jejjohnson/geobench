"""The fits of the page: three years with one noise, a window and two GPs, one year with every day, and two strange days.

pixi run dvc repro reports/gp-arctic-year/dvc.yaml:one
"""

import datetime as dt
import json

import numpy as np
from model import CONFIG as MODEL
from model import HERE, WAYS, Days, apart
from scipy.stats import norm

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def shown(way, grid):
    """Mean, its error bar, the spread of a reading, and the middle half and ends of the noise."""
    f, vf, g, vg = way.at(grid)
    low, high = (np.exp((g + s * 1.645 * np.sqrt(vg)) / 2) for s in (-1, 1))
    return dict(
        mean=f,
        error=np.sqrt(vf),
        spread=way.spread(grid),
        noise=np.exp(g / 2),
        low=low,
        high=high,
    )


if __name__ == "__main__":
    days, grid = Days(), np.arange(1.0, 366.5, CONFIG["grid"])
    f, s = days.truth(grid)
    said, ways = {}, {}
    for name, make in WAYS.items():
        ways[name] = make(*days.of(CONFIG["years"], CONFIG["every"]))
        said[name] = {k: v.tolist() for k, v in shown(ways[name], grid).items()} | dict(
            bound=ways[name].bound
        )
        if name != "window":
            said[name]["p"] = {
                k: float(np.exp(v)) for k, v in ways[name].p.items() if np.ndim(v) == 0
            }
    # one year at a time: every day against one day in eight
    said["alone"] = {}
    for every in (1, CONFIG["every"]):
        way = WAYS["two"](*days.of([CONFIG["alone"]], every))
        said["alone"][every] = {
            k: v.tolist() for k, v in shown(way, grid).items()
        } | dict(
            p={k: float(np.exp(v)) for k, v in way.p.items() if np.ndim(v) == 0},
            x=way.x.tolist(),
            y=(way.y + way.middle).tolist(),
        )
    # the warmest day of the record, and a winter day that is as far from its mean
    summer = dt.date(*CONFIG["summer"])
    k = np.flatnonzero(
        (days.year == summer.year) & (days.day == summer.timetuple().tm_yday)
    )[0]
    off = days.celsius - days.truth(np.arange(1, 367))[0][days.day.astype(int) - 1]
    first, last = CONFIG["winter"]["years"]
    winter = np.flatnonzero(
        (days.year >= first)
        & (days.year <= last)
        & (days.day >= 31 * (CONFIG["winter"]["months"][0] - 1) + 1)
        & (days.day <= 31 * CONFIG["winter"]["months"][1] - 3)
    )
    j = winter[np.argmin(abs(off[winter] - off[k]))]
    said["strange"] = []
    for i in (k, j):
        d, c = days.day[i : i + 1], days.celsius[i]
        row = dict(
            date=str(dt.date(int(days.year[i]), 1, 1) + dt.timedelta(int(d[0]) - 1)),
            celsius=float(c),
            off=float(off[i]),
        )
        near = days.celsius[days.climate & (apart(days.day, d[0]) <= MODEL["truth"])]
        row["warmer"] = [int((near >= c).sum()), len(near)]
        for name, way in ways.items():
            m, spread = float(way.at(d)[0][0]), float(way.spread(d)[0])
            row[name] = dict(
                mean=m,
                spread=spread,
                away=(c - m) / spread,
                chance=float(norm.sf((c - m) / spread)),
            )
        said["strange"].append(row)
    x, y = days.of(CONFIG["years"], CONFIG["every"])
    np.savez_compressed(
        HERE / "fits/one.npz",
        grid=grid,
        f=f,
        s=s,
        x=x,
        y=y,
        all_day=days.day[days.climate],
        all_celsius=days.celsius[days.climate].astype("float32"),
    )
    (HERE / "fits/one.json").write_text(json.dumps(said, indent=1))
    print(
        {n: said[n].get("p") for n in ways},
        {e: v["p"] for e, v in said["alone"].items()},
    )
    print(*said["strange"], sep="\n")
